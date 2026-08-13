//! The per-call state provider wrapper implementing shadow and serve modes.

use super::{
    config::StateCacheMode,
    generation::Generation,
    metrics::{CallTally, ReadKind},
    RpcStateCacheHandle,
};
use alloy_primitives::{map::HashSet, Address, BlockNumber, Bytes, StorageKey, StorageValue, B256};
use reth_errors::{ProviderError, ProviderResult};
use reth_execution_cache::CachedStatus;
use reth_primitives_traits::{Account, Bytecode, FastInstant as Instant};
use reth_storage_api::{
    AccountReader, BlockHashReader, BytecodeReader, HashedPostStateProvider, StateProofProvider,
    StateProvider, StateRootProvider, StorageRootProvider,
};
use reth_trie_common::{
    updates::TrieUpdates, AccountProof, ExecutionWitnessMode, HashedPostState, HashedStorage,
    MultiProof, MultiProofTargets, StorageMultiProof, StorageProof, TrieInput,
};
use revm::database::BundleState;
use std::{
    cell::{Cell, RefCell},
    sync::Arc,
};

/// Caps for per-call distinct-key tracking (protects giant simulations).
const MAX_DISTINCT_ACCOUNTS: usize = 8_192;
const MAX_DISTINCT_SLOTS: usize = 65_536;

/// Per-call bookkeeping. `Cell`/`RefCell` because a call runs on one blocking
/// thread; the wrapper is `Send` but never shared (`StateProviderBox` is not `Sync`).
#[derive(Debug)]
struct CallCounters {
    tally: CallTally,
    /// Present only when `RETH_RPC_STATE_CACHE_DEBUG` is set. Boxed so the default path
    /// carries one null pointer instead of two hash sets it will never fill.
    debug: Option<Box<DebugCounters>>,
}

impl CallCounters {
    fn new(debug: bool) -> Self {
        Self {
            tally: CallTally::default(),
            debug: debug.then(|| Box::new(DebugCounters::default())),
        }
    }
}

/// A per-call `StateProvider` pinned to one cache generation.
///
/// `shadow` mode: every read goes to the underlying provider (the returned
/// value is always provider truth); the cache is filled and, on would-be hits,
/// the cached value is verified against the provider value.
/// `serve` mode: cache hits skip the provider; misses read through and fill.
#[derive(Debug)]
pub struct RpcCachedStateProvider<S> {
    inner: S,
    pub(crate) generation: Arc<Generation>,
    handle: RpcStateCacheHandle,
    call: CallCounters,
}

impl<S> RpcCachedStateProvider<S> {
    /// Wraps `inner`, pinning `generation` for this call's lifetime.
    pub fn new(inner: S, generation: Arc<Generation>, handle: RpcStateCacheHandle) -> Self {
        let call = CallCounters::new(handle.config().debug);
        Self { inner, generation, handle, call }
    }

    /// Runs a provider read, sampling its duration 1-in-N when diagnostics are enabled.
    fn timed<T>(
        &self,
        kind: ReadKind,
        read: impl FnOnce() -> ProviderResult<T>,
    ) -> ProviderResult<T> {
        let Some(debug) = self.call.debug.as_deref() else { return read() };
        let n = debug.reads_seen.get();
        debug.reads_seen.set(n + 1);
        let rate = self.handle.config().timing_sample_rate;
        if n.is_multiple_of(rate) {
            let start = Instant::now();
            let out = read();
            let nanos = start.elapsed().as_nanos() as u64;
            debug
                .provider_nanos
                .set(debug.provider_nanos.get().saturating_add(nanos.saturating_mul(rate)));
            self.handle
                .metrics()
                .duration_histogram(kind)
                .record(std::time::Duration::from_nanos(nanos).as_secs_f64());
            out
        } else {
            read()
        }
    }

    fn record_hit(&self, kind: ReadKind) {
        if let Some(debug) = self.call.debug.as_deref() {
            debug.logical_reads.set(debug.logical_reads.get() + 1);
        }
        self.call.tally.record_hit(kind);
    }

    fn record_miss(&self, kind: ReadKind) {
        if let Some(debug) = self.call.debug.as_deref() {
            debug.logical_reads.set(debug.logical_reads.get() + 1);
        }
        self.call.tally.record_miss(kind);
    }

    fn record_mismatch(&self, kind: ReadKind) {
        self.handle.metrics().shadow_mismatches_total.increment(1);
        self.handle.stats().shadow_mismatches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tracing::error!(
            target: "rpc::state_cache",
            ?kind,
            head = ?self.generation.head_hash,
            "shadow cache value mismatch — coherence bug"
        );
    }

    /// Publishes this call's batched hit/miss counts to the shared counters.
    ///
    /// Idempotent — the tally resets as it drains, so `Drop` calling it after an explicit
    /// flush cannot double-count.
    pub(crate) fn flush_call_metrics(&self) {
        self.call.tally.drain_into(self.handle.metrics(), self.handle.stats());
    }

    fn note_distinct_account(&self, address: Address) {
        let Some(debug) = self.call.debug.as_deref() else { return };
        let mut set = debug.distinct_accounts.borrow_mut();
        if set.len() < MAX_DISTINCT_ACCOUNTS || set.contains(&address) {
            set.insert(address);
        } else {
            debug.overflowed.set(true);
        }
    }

    fn note_distinct_slot(&self, address: Address, key: StorageKey) {
        let Some(debug) = self.call.debug.as_deref() else { return };
        let mut set = debug.distinct_slots.borrow_mut();
        if set.len() < MAX_DISTINCT_SLOTS || set.contains(&(address, key)) {
            set.insert((address, key));
        } else {
            debug.overflowed.set(true);
        }
    }

    fn is_serve(&self) -> bool {
        self.handle.mode() == StateCacheMode::Serve
    }
}

impl<S> Drop for RpcCachedStateProvider<S> {
    fn drop(&mut self) {
        self.flush_call_metrics();
        let Some(debug) = self.call.debug.as_deref() else { return };
        let metrics = self.handle.metrics();
        let reads = debug.logical_reads.get();
        metrics.call_reads.record(reads as f64);
        metrics.call_distinct_accounts.record(debug.distinct_accounts.borrow().len() as f64);
        metrics.call_distinct_storage_slots.record(debug.distinct_slots.borrow().len() as f64);
        if debug.overflowed.get() {
            metrics.call_distinct_overflow_total.increment(1);
        }
        let wall = debug.started.elapsed().as_nanos() as u64;
        if wall > 0 && reads > 0 {
            metrics
                .call_provider_time_share
                .record((debug.provider_nanos.get() as f64 / wall as f64).min(1.0));
        }
    }
}

/// Diagnostic counters collected only when debug instrumentation is enabled.
#[derive(Debug)]
struct DebugCounters {
    started: Instant,
    /// Provider reads issued (drives timing sampling; hits skip this in serve mode).
    reads_seen: Cell<u64>,
    /// Logical state reads (hits + misses) — the spec's "total reads per call".
    logical_reads: Cell<u64>,
    provider_nanos: Cell<u64>,
    distinct_accounts: RefCell<HashSet<Address>>,
    distinct_slots: RefCell<HashSet<(Address, StorageKey)>>,
    overflowed: Cell<bool>,
}

impl Default for DebugCounters {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            reads_seen: Cell::new(0),
            logical_reads: Cell::new(0),
            provider_nanos: Cell::new(0),
            distinct_accounts: RefCell::new(HashSet::default()),
            distinct_slots: RefCell::new(HashSet::default()),
            overflowed: Cell::new(false),
        }
    }
}

/// Zero-storage normalization, identical to the engine cache's convention:
/// a cached zero means "known zero", surfaced to callers as `None`.
#[inline]
fn nonzero_storage_value(value: StorageValue) -> Option<StorageValue> {
    if value.is_zero() {
        None
    } else {
        Some(value)
    }
}

impl<S: AccountReader> AccountReader for RpcCachedStateProvider<S> {
    fn basic_account(&self, address: &Address) -> ProviderResult<Option<Account>> {
        self.note_distinct_account(*address);
        if self.is_serve() {
            match self.generation.cache.get_or_try_insert_account_with(*address, || {
                self.timed(ReadKind::Account, || self.inner.basic_account(address))
            })? {
                CachedStatus::Cached(value) => {
                    self.record_hit(ReadKind::Account);
                    Ok(value)
                }
                CachedStatus::NotCached(value) => {
                    self.record_miss(ReadKind::Account);
                    if value.is_none() {
                        self.call.tally.record_account_negative();
                    }
                    Ok(value)
                }
            }
        } else {
            let truth = self.timed(ReadKind::Account, || self.inner.basic_account(address))?;
            match self
                .generation
                .cache
                .get_or_try_insert_account_with(*address, || Ok::<_, ProviderError>(truth))?
            {
                CachedStatus::Cached(cached) => {
                    self.record_hit(ReadKind::Account);
                    if cached != truth {
                        self.record_mismatch(ReadKind::Account);
                    }
                }
                CachedStatus::NotCached(_) => {
                    self.record_miss(ReadKind::Account);
                    if truth.is_none() {
                        self.call.tally.record_account_negative();
                    }
                }
            }
            Ok(truth)
        }
    }
}

impl<S: BytecodeReader> BytecodeReader for RpcCachedStateProvider<S> {
    fn bytecode_by_hash(&self, code_hash: &B256) -> ProviderResult<Option<Bytecode>> {
        if self.is_serve() {
            if let Some(code) = self.handle.code_lru_get(code_hash) {
                self.record_hit(ReadKind::Code);
                return Ok(Some(code))
            }
            if self.generation.is_code_absent(code_hash) {
                self.record_hit(ReadKind::Code);
                return Ok(None)
            }
            self.record_miss(ReadKind::Code);
            let truth = self.timed(ReadKind::Code, || self.inner.bytecode_by_hash(code_hash))?;
            match &truth {
                Some(code) => self.handle.code_lru_insert(*code_hash, code.clone()),
                None => {
                    self.generation.insert_code_absent(*code_hash);
                    self.call.tally.record_code_negative();
                }
            }
            Ok(truth)
        } else {
            let truth = self.timed(ReadKind::Code, || self.inner.bytecode_by_hash(code_hash))?;
            if let Some(cached) = self.handle.code_lru_get(code_hash) {
                self.record_hit(ReadKind::Code);
                if truth.as_ref() != Some(&cached) {
                    self.record_mismatch(ReadKind::Code);
                }
            } else if self.generation.is_code_absent(code_hash) {
                self.record_hit(ReadKind::Code);
                if truth.is_some() {
                    self.record_mismatch(ReadKind::Code);
                }
            } else {
                self.record_miss(ReadKind::Code);
                match &truth {
                    Some(code) => self.handle.code_lru_insert(*code_hash, code.clone()),
                    None => {
                        self.generation.insert_code_absent(*code_hash);
                        self.call.tally.record_code_negative();
                    }
                }
            }
            Ok(truth)
        }
    }
}

impl<S: StateProvider> StateProvider for RpcCachedStateProvider<S> {
    fn storage(
        &self,
        account: Address,
        storage_key: StorageKey,
    ) -> ProviderResult<Option<StorageValue>> {
        self.note_distinct_slot(account, storage_key);
        if self.is_serve() {
            match self.generation.cache.get_or_try_insert_storage_with(
                account,
                storage_key,
                || {
                    self.timed(ReadKind::Storage, || self.inner.storage(account, storage_key))
                        .map(Option::unwrap_or_default)
                },
            )? {
                CachedStatus::Cached(value) => {
                    self.record_hit(ReadKind::Storage);
                    Ok(nonzero_storage_value(value))
                }
                CachedStatus::NotCached(value) => {
                    self.record_miss(ReadKind::Storage);
                    if value.is_zero() {
                        self.call.tally.record_storage_zero();
                    }
                    Ok(nonzero_storage_value(value))
                }
            }
        } else {
            let truth =
                self.timed(ReadKind::Storage, || self.inner.storage(account, storage_key))?;
            match self.generation.cache.get_or_try_insert_storage_with(
                account,
                storage_key,
                || Ok::<_, ProviderError>(truth.unwrap_or_default()),
            )? {
                CachedStatus::Cached(cached) => {
                    self.record_hit(ReadKind::Storage);
                    if nonzero_storage_value(cached) != truth.filter(|value| !value.is_zero()) {
                        self.record_mismatch(ReadKind::Storage);
                    }
                }
                CachedStatus::NotCached(_) => {
                    self.record_miss(ReadKind::Storage);
                    if truth.is_none_or(|value| value.is_zero()) {
                        self.call.tally.record_storage_zero();
                    }
                }
            }
            Ok(truth)
        }
    }
}

impl<S: BlockHashReader> BlockHashReader for RpcCachedStateProvider<S> {
    fn block_hash(&self, number: BlockNumber) -> ProviderResult<Option<B256>> {
        if self.is_serve() {
            if let Some(hash) = self.generation.get_block_hash(number) {
                self.record_hit(ReadKind::BlockHash);
                return Ok(Some(hash))
            }
            self.record_miss(ReadKind::BlockHash);
            let truth = self.timed(ReadKind::BlockHash, || self.inner.block_hash(number))?;
            if let Some(hash) = truth {
                self.generation.insert_block_hash(number, hash);
            }
            Ok(truth)
        } else {
            let truth = self.timed(ReadKind::BlockHash, || self.inner.block_hash(number))?;
            match self.generation.get_block_hash(number) {
                Some(cached) => {
                    self.record_hit(ReadKind::BlockHash);
                    if Some(cached) != truth {
                        self.record_mismatch(ReadKind::BlockHash);
                    }
                }
                None => {
                    self.record_miss(ReadKind::BlockHash);
                    if let Some(hash) = truth {
                        self.generation.insert_block_hash(number, hash);
                    }
                }
            }
            Ok(truth)
        }
    }

    fn canonical_hashes_range(
        &self,
        start: BlockNumber,
        end: BlockNumber,
    ) -> ProviderResult<Vec<B256>> {
        self.inner.canonical_hashes_range(start, end)
    }
}

impl<S: StateRootProvider> StateRootProvider for RpcCachedStateProvider<S> {
    fn state_root(&self, hashed_state: HashedPostState) -> ProviderResult<B256> {
        self.inner.state_root(hashed_state)
    }

    fn state_root_from_nodes(&self, input: TrieInput) -> ProviderResult<B256> {
        self.inner.state_root_from_nodes(input)
    }

    fn state_root_with_updates(
        &self,
        hashed_state: HashedPostState,
    ) -> ProviderResult<(B256, TrieUpdates)> {
        self.inner.state_root_with_updates(hashed_state)
    }

    fn state_root_from_nodes_with_updates(
        &self,
        input: TrieInput,
    ) -> ProviderResult<(B256, TrieUpdates)> {
        self.inner.state_root_from_nodes_with_updates(input)
    }
}

impl<S: StorageRootProvider> StorageRootProvider for RpcCachedStateProvider<S> {
    fn storage_root(
        &self,
        address: Address,
        hashed_storage: HashedStorage,
    ) -> ProviderResult<B256> {
        self.inner.storage_root(address, hashed_storage)
    }

    fn storage_proof(
        &self,
        address: Address,
        slot: B256,
        hashed_storage: HashedStorage,
    ) -> ProviderResult<StorageProof> {
        self.inner.storage_proof(address, slot, hashed_storage)
    }

    fn storage_multiproof(
        &self,
        address: Address,
        slots: &[B256],
        hashed_storage: HashedStorage,
    ) -> ProviderResult<StorageMultiProof> {
        self.inner.storage_multiproof(address, slots, hashed_storage)
    }
}

impl<S: StateProofProvider> StateProofProvider for RpcCachedStateProvider<S> {
    fn proof(
        &self,
        input: TrieInput,
        address: Address,
        slots: &[B256],
    ) -> ProviderResult<AccountProof> {
        self.inner.proof(input, address, slots)
    }

    fn multiproof(
        &self,
        input: TrieInput,
        targets: MultiProofTargets,
    ) -> ProviderResult<MultiProof> {
        self.inner.multiproof(input, targets)
    }

    fn witness(
        &self,
        input: TrieInput,
        target: HashedPostState,
        mode: ExecutionWitnessMode,
    ) -> ProviderResult<Vec<Bytes>> {
        self.inner.witness(input, target, mode)
    }
}

impl<S: HashedPostStateProvider> HashedPostStateProvider for RpcCachedStateProvider<S> {
    fn hashed_post_state(&self, bundle_state: &BundleState) -> HashedPostState {
        self.inner.hashed_post_state(bundle_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state_cache::{
        config::{RpcStateCacheConfig, StateCacheMode},
        generation::PublishCause,
    };
    use alloy_primitives::{keccak256, Address, Bytes, B256, U256};
    use reth_primitives_traits::Account;
    use reth_provider::test_utils::{ExtendedAccount, MockEthProvider};
    use std::sync::atomic::Ordering;

    fn test_handle_with_debug(mode: StateCacheMode, debug: bool) -> RpcStateCacheHandle {
        RpcStateCacheHandle::new(RpcStateCacheConfig {
            mode,
            generation_bytes: 1_000,
            code_lru_entries: 16,
            timing_sample_rate: 1,
            debug,
        })
    }

    pub(super) fn test_handle(mode: StateCacheMode) -> RpcStateCacheHandle {
        test_handle_with_debug(mode, false)
    }

    pub(super) fn pinned(
        handle: &RpcStateCacheHandle,
        provider: MockEthProvider,
    ) -> RpcCachedStateProvider<MockEthProvider> {
        let head = B256::random();
        handle.publish(head, 1, PublishCause::Commit);
        let generation = handle.generation_for(head).unwrap();
        RpcCachedStateProvider::new(provider, generation, handle.clone())
    }

    #[test]
    fn serve_hit_is_served_from_cache_not_provider() {
        let handle = test_handle(StateCacheMode::Serve);
        let address = Address::random();
        let account = Account { nonce: 3, balance: U256::from(100), bytecode_hash: None };
        let wrapper = pinned(&handle, MockEthProvider::default());
        wrapper.generation.cache.insert_account(address, Some(account));

        let got = wrapper.basic_account(&address).unwrap();
        assert_eq!(got, Some(account));
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().account_misses.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn serve_miss_fills_then_hits() {
        let handle = test_handle(StateCacheMode::Serve);
        let address = Address::random();
        let provider = MockEthProvider::default();
        provider.add_account(address, ExtendedAccount::new(1, U256::from(42)));
        let wrapper = pinned(&handle, provider);

        let first = wrapper.basic_account(&address).unwrap().expect("account exists");
        assert_eq!(first.nonce, 1);
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().account_misses.load(Ordering::Relaxed), 1);

        let second = wrapper.basic_account(&address).unwrap().expect("account exists");
        assert_eq!(second, first);
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn serve_caches_negative_account() {
        let handle = test_handle(StateCacheMode::Serve);
        let address = Address::random();
        let wrapper = pinned(&handle, MockEthProvider::default());

        assert_eq!(wrapper.basic_account(&address).unwrap(), None);
        assert_eq!(wrapper.basic_account(&address).unwrap(), None);
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().account_misses.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1, "absence is a hit");
    }

    #[test]
    fn serve_caches_zero_storage() {
        let handle = test_handle(StateCacheMode::Serve);
        let address = Address::random();
        let provider = MockEthProvider::default();
        provider.add_account(address, ExtendedAccount::new(0, U256::ZERO));
        let wrapper = pinned(&handle, provider);
        let slot = B256::random().into();

        assert_eq!(wrapper.storage(address, slot).unwrap(), None);
        assert_eq!(wrapper.storage(address, slot).unwrap(), None);
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().storage_misses.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().storage_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn serve_storage_round_trips_value() {
        let handle = test_handle(StateCacheMode::Serve);
        let address = Address::random();
        let slot: alloy_primitives::StorageKey = B256::random().into();
        let value = U256::from(1234);
        let provider = MockEthProvider::default();
        provider.add_account(
            address,
            ExtendedAccount::new(0, U256::ZERO).extend_storage([(slot, value)]),
        );
        let wrapper = pinned(&handle, provider);

        assert_eq!(wrapper.storage(address, slot).unwrap(), Some(value));
        assert_eq!(wrapper.storage(address, slot).unwrap(), Some(value));
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().storage_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn serve_code_uses_global_lru_across_generations() {
        let handle = test_handle(StateCacheMode::Serve);
        let code = Bytes::from(vec![0x60, 0x00, 0x60, 0x00]);
        let code_hash = keccak256(&code);
        let address = Address::random();
        let provider = MockEthProvider::default();
        provider
            .add_account(address, ExtendedAccount::new(0, U256::ZERO).with_bytecode(code.clone()));
        let wrapper = pinned(&handle, provider);

        let first = wrapper.bytecode_by_hash(&code_hash).unwrap().expect("code exists");
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().code_misses.load(Ordering::Relaxed), 1);

        let wrapper2 = pinned(&handle, MockEthProvider::default());
        let second = wrapper2.bytecode_by_hash(&code_hash).unwrap().expect("code from LRU");
        assert_eq!(second, first);
        wrapper2.flush_call_metrics();
        assert_eq!(handle.stats().code_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn serve_caches_absent_code_per_generation() {
        let handle = test_handle(StateCacheMode::Serve);
        let code_hash = B256::random();
        let wrapper = pinned(&handle, MockEthProvider::default());

        assert_eq!(wrapper.bytecode_by_hash(&code_hash).unwrap(), None);
        assert_eq!(wrapper.bytecode_by_hash(&code_hash).unwrap(), None);
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().code_misses.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().code_hits.load(Ordering::Relaxed), 1, "absence is a hit");
        assert!(wrapper.generation.is_code_absent(&code_hash));
    }

    #[test]
    fn serve_block_hash_caches_in_generation() {
        let handle = test_handle(StateCacheMode::Serve);
        let wrapper = pinned(&handle, MockEthProvider::default());
        wrapper.generation.insert_block_hash(9, B256::repeat_byte(0xab));
        assert_eq!(wrapper.block_hash(9).unwrap(), Some(B256::repeat_byte(0xab)));
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().block_hash_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn shadow_returns_provider_truth_and_flags_mismatch() {
        let handle = test_handle(StateCacheMode::Shadow);
        let address = Address::random();
        let poisoned = Account { nonce: 9, balance: U256::from(9), bytecode_hash: None };
        let wrapper = pinned(&handle, MockEthProvider::default());
        wrapper.generation.cache.insert_account(address, Some(poisoned));

        let got = wrapper.basic_account(&address).unwrap();
        assert_eq!(got, None, "shadow must always serve provider truth");
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().shadow_mismatches.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn shadow_fill_then_clean_hit_has_no_mismatch() {
        let handle = test_handle(StateCacheMode::Shadow);
        let address = Address::random();
        let provider = MockEthProvider::default();
        provider.add_account(address, ExtendedAccount::new(5, U256::from(500)));
        let wrapper = pinned(&handle, provider);

        let first = wrapper.basic_account(&address).unwrap();
        let second = wrapper.basic_account(&address).unwrap();
        assert_eq!(first, second);
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().account_misses.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().shadow_mismatches.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn shadow_storage_zero_vs_absent_is_not_a_mismatch() {
        let handle = test_handle(StateCacheMode::Shadow);
        let address = Address::random();
        let provider = MockEthProvider::default();
        provider.add_account(address, ExtendedAccount::new(0, U256::ZERO));
        let wrapper = pinned(&handle, provider);
        let slot: alloy_primitives::StorageKey = B256::random().into();

        assert_eq!(wrapper.storage(address, slot).unwrap(), None);
        assert_eq!(wrapper.storage(address, slot).unwrap(), None);
        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().shadow_mismatches.load(Ordering::Relaxed), 0);
        assert_eq!(handle.stats().storage_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn counters_publish_on_flush_not_per_read() {
        let handle = test_handle(StateCacheMode::Serve);
        let address = Address::random();
        let provider = MockEthProvider::default();
        provider.add_account(address, ExtendedAccount::new(1, U256::from(42)));
        let wrapper = pinned(&handle, provider);

        let _ = wrapper.basic_account(&address).unwrap();
        let _ = wrapper.basic_account(&address).unwrap();
        assert_eq!(
            handle.stats().account_misses.load(Ordering::Relaxed),
            0,
            "reads must not touch the shared counters"
        );

        wrapper.flush_call_metrics();
        assert_eq!(handle.stats().account_misses.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1);

        drop(wrapper);
        assert_eq!(
            handle.stats().account_misses.load(Ordering::Relaxed),
            1,
            "the Drop flush must not double-count an already-flushed call"
        );
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1);
    }

    /// `Drop` is the only non-test caller of `flush_call_metrics` — every other test flushes
    /// explicitly first. Without this test, deleting the flush from `Drop` would leave the
    /// suite green while production silently reported zero hits and misses forever.
    #[test]
    fn drop_publishes_counters_without_explicit_flush() {
        let handle = test_handle(StateCacheMode::Serve);
        let address = Address::random();
        let provider = MockEthProvider::default();
        provider.add_account(address, ExtendedAccount::new(1, U256::from(42)));
        let wrapper = pinned(&handle, provider);

        let _ = wrapper.basic_account(&address).unwrap(); // miss, fills the cache
        let _ = wrapper.basic_account(&address).unwrap(); // hit

        drop(wrapper); // no explicit flush_call_metrics() call

        assert_eq!(handle.stats().account_misses.load(Ordering::Relaxed), 1);
        assert_eq!(handle.stats().account_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn diagnostics_allocate_only_in_debug_mode() {
        let address = Address::random();
        let slot: alloy_primitives::StorageKey = B256::random();
        let value = U256::from(9);

        // Populate the account so `storage` exercises a real read rather than a provider error.
        let seeded = || {
            let provider = MockEthProvider::default();
            provider.add_account(
                address,
                ExtendedAccount::new(0, U256::ZERO).extend_storage([(slot, value)]),
            );
            provider
        };

        let lean = test_handle_with_debug(StateCacheMode::Serve, false);
        let quiet = pinned(&lean, seeded());
        let _ = quiet.basic_account(&address).unwrap();
        let _ = quiet.storage(address, slot).unwrap();
        assert!(quiet.call.debug.is_none(), "default path must not build the diagnostic sets");

        let loud = test_handle_with_debug(StateCacheMode::Serve, true);
        let noisy = pinned(&loud, seeded());
        let _ = noisy.basic_account(&address).unwrap();
        let _ = noisy.storage(address, slot).unwrap();
        let debug = noisy.call.debug.as_deref().expect("debug mode tracks diagnostics");
        assert_eq!(debug.distinct_accounts.borrow().len(), 1);
        assert_eq!(debug.distinct_slots.borrow().len(), 1);
    }
}
