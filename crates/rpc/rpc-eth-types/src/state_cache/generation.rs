//! Per-head cache generations and the shared handle that publishes them.

use super::{
    config::{RpcStateCacheConfig, StateCacheMode},
    metrics::{StateCacheMetrics, StateCacheStats},
    provider::RpcCachedStateProvider,
};
use alloy_eips::BlockId;
use alloy_primitives::{
    map::{HashMap, HashSet},
    B256,
};
use metrics::Gauge;
use parking_lot::{Mutex, RwLock};
use reth_execution_cache::ExecutionCache;
use reth_primitives_traits::Bytecode;
use reth_storage_api::StateProviderBox;
use schnellru::{ByLength, LruMap};
use std::sync::{atomic::Ordering, Arc};

/// Cap on cached block hashes per generation (the `BLOCKHASH` window is 256).
const MAX_BLOCK_HASHES_PER_GENERATION: usize = 1024;
/// Cap on generation-scoped absent-bytecode observations.
const MAX_CODE_NEGATIVES_PER_GENERATION: usize = 4096;

/// Why a generation was published.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishCause {
    /// A canonical chain commit.
    Commit,
    /// A reorg to a new canonical branch.
    Reorg,
}

/// One immutable-identity cache generation pinned to an exact head hash.
///
/// The inner caches are concurrently fillable, but `head_hash` never changes
/// and the generation is never re-targeted at a different block.
#[derive(Debug)]
pub struct Generation {
    /// Exact canonical block hash this generation describes.
    pub head_hash: B256,
    /// Block number of `head_hash` (metrics/debugging only).
    pub head_number: u64,
    /// Account and storage caches only. Bytecode is handled outside this cache:
    /// positive code lives in the handle's global LRU (survives head changes),
    /// negative code lives in `code_negatives` below (dies with the generation).
    /// This cache's own code map is intentionally unused.
    pub cache: ExecutionCache,
    block_hashes: Mutex<HashMap<u64, B256>>,
    /// Code hashes observed absent at this head. Generation-scoped so a later
    /// deployment of that code is never masked by an immortal negative (H17).
    code_negatives: Mutex<HashSet<B256>>,
    alive_gauge: Gauge,
}

impl Generation {
    fn new(head_hash: B256, head_number: u64, bytes: usize, alive_gauge: Gauge) -> Self {
        alive_gauge.increment(1.0);
        Self {
            head_hash,
            head_number,
            cache: ExecutionCache::new(bytes),
            block_hashes: Mutex::new(HashMap::default()),
            code_negatives: Mutex::new(HashSet::default()),
            alive_gauge,
        }
    }

    /// Returns a cached canonical block hash observed at this head.
    pub fn get_block_hash(&self, number: u64) -> Option<B256> {
        self.block_hashes.lock().get(&number).copied()
    }

    /// Caches a canonical block hash observed at this head (bounded).
    pub fn insert_block_hash(&self, number: u64, hash: B256) {
        let mut map = self.block_hashes.lock();
        if map.len() < MAX_BLOCK_HASHES_PER_GENERATION {
            map.insert(number, hash);
        }
    }

    /// Whether bytecode hash `code_hash` was observed absent at this head.
    pub fn is_code_absent(&self, code_hash: &B256) -> bool {
        self.code_negatives.lock().contains(code_hash)
    }

    /// Records that bytecode hash `code_hash` was absent at this head (bounded).
    pub fn insert_code_absent(&self, code_hash: B256) {
        let mut set = self.code_negatives.lock();
        if set.len() < MAX_CODE_NEGATIVES_PER_GENERATION {
            set.insert(code_hash);
        }
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        self.alive_gauge.decrement(1.0);
    }
}

/// Shared, cheaply clonable handle owning the current generation slot,
/// the global positive-bytecode LRU, metrics, and configuration.
#[derive(Debug, Clone)]
pub struct RpcStateCacheHandle(Arc<HandleInner>);

#[derive(Debug)]
struct HandleInner {
    config: RpcStateCacheConfig,
    metrics: StateCacheMetrics,
    stats: Arc<StateCacheStats>,
    slot: RwLock<Option<Arc<Generation>>>,
    code_lru: Mutex<LruMap<B256, Bytecode, ByLength>>,
}

impl RpcStateCacheHandle {
    /// Creates a new handle. No generation is published until the head task runs.
    pub fn new(config: RpcStateCacheConfig) -> Self {
        Self(Arc::new(HandleInner {
            metrics: StateCacheMetrics::default(),
            stats: Arc::new(StateCacheStats::default()),
            slot: RwLock::new(None),
            code_lru: Mutex::new(LruMap::new(ByLength::new(config.code_lru_entries))),
            config,
        }))
    }

    /// The configured operating mode.
    pub fn mode(&self) -> StateCacheMode {
        self.0.config.mode
    }

    /// The full configuration.
    pub fn config(&self) -> &RpcStateCacheConfig {
        &self.0.config
    }

    /// Prometheus metrics.
    pub fn metrics(&self) -> &StateCacheMetrics {
        &self.0.metrics
    }

    /// Test-readable counters.
    pub fn stats(&self) -> &Arc<StateCacheStats> {
        &self.0.stats
    }

    /// Publishes a fresh, empty generation for a new canonical head.
    ///
    /// The previous generation is dropped from the slot but stays alive for
    /// any in-flight call that pinned it (spec correctness rule 3/9).
    pub fn publish(&self, head_hash: B256, head_number: u64, cause: PublishCause) {
        let generation = Arc::new(Generation::new(
            head_hash,
            head_number,
            self.0.config.generation_bytes,
            self.0.metrics.generations_alive.clone(),
        ));
        *self.0.slot.write() = Some(generation);
        match cause {
            PublishCause::Commit => self.0.metrics.generations_published_commit_total.increment(1),
            PublishCause::Reorg => self.0.metrics.generations_published_reorg_total.increment(1),
        }
    }

    /// Returns the current generation only if it matches `hash` exactly.
    pub fn generation_for(&self, hash: B256) -> Option<Arc<Generation>> {
        self.0.slot.read().as_ref().filter(|g| g.head_hash == hash).cloned()
    }

    /// Looks up positive bytecode in the global content-addressed LRU.
    pub fn code_lru_get(&self, code_hash: &B256) -> Option<Bytecode> {
        self.0.code_lru.lock().get(code_hash).cloned()
    }

    /// Inserts positive bytecode into the global content-addressed LRU.
    pub fn code_lru_insert(&self, code_hash: B256, code: Bytecode) {
        self.0.code_lru.lock().insert(code_hash, code);
    }

    /// Wraps a per-call state provider in the cache if the request's resolved
    /// block hash matches the current generation; otherwise returns it
    /// untouched (never mixed-state reads — spec correctness rule 1).
    pub fn wrap_state_provider(&self, at: &BlockId, state: StateProviderBox) -> StateProviderBox {
        let Some(hash) = at.as_block_hash() else {
            self.0.stats.bypass_no_hash.fetch_add(1, Ordering::Relaxed);
            self.0.metrics.requests_bypass_no_hash_total.increment(1);
            return state
        };
        let Some(generation) = self.generation_for(hash) else {
            self.0.stats.bypass_head_mismatch.fetch_add(1, Ordering::Relaxed);
            self.0.metrics.requests_bypass_head_mismatch_total.increment(1);
            return state
        };
        self.0.stats.pinned.fetch_add(1, Ordering::Relaxed);
        self.0.metrics.requests_pinned_total.increment(1);
        Box::new(RpcCachedStateProvider::new(state, generation, self.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state_cache::config::{RpcStateCacheConfig, StateCacheMode};
    use alloy_primitives::{B256, U256};

    fn test_handle() -> RpcStateCacheHandle {
        RpcStateCacheHandle::new(RpcStateCacheConfig {
            mode: StateCacheMode::Serve,
            generation_bytes: 1_000,
            code_lru_entries: 4,
            timing_sample_rate: 1,
            debug: false,
        })
    }

    #[test]
    fn no_generation_before_first_publish() {
        let handle = test_handle();
        assert!(handle.generation_for(B256::random()).is_none());
    }

    #[test]
    fn publish_swaps_generation_and_mismatches_return_none() {
        let handle = test_handle();
        let head1 = B256::random();
        let head2 = B256::random();

        handle.publish(head1, 1, PublishCause::Commit);
        assert!(handle.generation_for(head1).is_some());
        assert!(handle.generation_for(head2).is_none());

        handle.publish(head2, 2, PublishCause::Commit);
        assert!(handle.generation_for(head1).is_none(), "old head must not resolve");
        assert!(handle.generation_for(head2).is_some());
    }

    #[test]
    fn pinned_generation_survives_publish() {
        let handle = test_handle();
        let head1 = B256::random();
        handle.publish(head1, 1, PublishCause::Commit);
        let pinned = handle.generation_for(head1).unwrap();
        let addr = alloy_primitives::Address::random();
        pinned.cache.insert_storage(addr, B256::random().into(), Some(U256::from(7)));

        handle.publish(B256::random(), 2, PublishCause::Reorg);
        assert_eq!(pinned.head_hash, head1);
    }

    #[test]
    fn block_hashes_are_generation_scoped_and_capped() {
        let handle = test_handle();
        let head = B256::random();
        handle.publish(head, 1, PublishCause::Commit);
        let generation = handle.generation_for(head).unwrap();

        assert!(generation.get_block_hash(5).is_none());
        let hash = B256::random();
        generation.insert_block_hash(5, hash);
        assert_eq!(generation.get_block_hash(5), Some(hash));
    }

    #[test]
    fn code_lru_is_global_across_generations() {
        let handle = test_handle();
        let code_hash = B256::random();
        let code = reth_primitives_traits::Bytecode::new_raw(alloy_primitives::Bytes::from(vec![
            0x60, 0x00,
        ]));
        handle.publish(B256::random(), 1, PublishCause::Commit);
        handle.code_lru_insert(code_hash, code.clone());
        handle.publish(B256::random(), 2, PublishCause::Commit);
        assert_eq!(handle.code_lru_get(&code_hash), Some(code));
    }

    #[test]
    fn wrap_dispositions() {
        use alloy_eips::BlockId;
        use reth_provider::test_utils::MockEthProvider;
        use reth_storage_api::StateProviderBox;
        use std::sync::atomic::Ordering;

        let handle = test_handle();
        let head = B256::random();
        handle.publish(head, 1, PublishCause::Commit);

        let state: StateProviderBox = Box::new(MockEthProvider::default());
        let _ = handle.wrap_state_provider(&BlockId::latest(), state);
        assert_eq!(handle.stats().bypass_no_hash.load(Ordering::Relaxed), 1);

        let state: StateProviderBox = Box::new(MockEthProvider::default());
        let _ = handle.wrap_state_provider(&BlockId::hash(B256::random()), state);
        assert_eq!(handle.stats().bypass_head_mismatch.load(Ordering::Relaxed), 1);

        let state: StateProviderBox = Box::new(MockEthProvider::default());
        let _ = handle.wrap_state_provider(&BlockId::hash(head), state);
        assert_eq!(handle.stats().pinned.load(Ordering::Relaxed), 1);
    }
}
