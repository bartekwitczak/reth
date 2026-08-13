//! Sharded, content-addressed cache for positive bytecode.

use alloy_primitives::B256;
use parking_lot::Mutex;
use reth_primitives_traits::Bytecode;
use schnellru::{ByLength, LruMap};

/// Number of independent shards.
///
/// Code hashes are keccak outputs, so any bits index the shards evenly. 64 is chosen to keep
/// per-shard lock contention low at RPC fan-out while leaving each shard's LRU large enough
/// for eviction to behave sensibly at the default 32,768-entry budget.
const SHARDS: usize = 64;

/// A bounded cache of contract bytecode keyed by code hash, striped across [`SHARDS`] locks.
///
/// Entries stay valid across head changes because bytecode is content-addressed: `keccak(code)`
/// names the code itself, not a position in the chain.
///
/// Striping matters because an LRU's `get` reorders recency and therefore needs the exclusive
/// lock — a single lock would serialize every `eth_call`, since practically all of them load
/// code.
#[derive(Debug)]
pub struct ShardedCodeCache {
    shards: Box<[PaddedShard]>,
}

impl ShardedCodeCache {
    /// Creates a cache holding at most `total_entries`, divided evenly across shards.
    ///
    /// Each shard holds at least one entry, so a budget smaller than [`SHARDS`] still caches
    /// rather than discarding every insert.
    pub fn new(total_entries: u32) -> Self {
        let per_shard = (total_entries / SHARDS as u32).max(1);
        Self {
            shards: (0..SHARDS)
                .map(|_| PaddedShard(Mutex::new(LruMap::new(ByLength::new(per_shard)))))
                .collect(),
        }
    }

    /// Returns the bytecode cached under `code_hash`, if any.
    pub fn get(&self, code_hash: &B256) -> Option<Bytecode> {
        self.shard(code_hash).0.lock().get(code_hash).cloned()
    }

    /// Caches `code` under `code_hash`.
    pub fn insert(&self, code_hash: B256, code: Bytecode) {
        self.shard(&code_hash).0.lock().insert(code_hash, code);
    }

    fn shard(&self, code_hash: &B256) -> &PaddedShard {
        &self.shards[code_hash.0[0] as usize % SHARDS]
    }
}

/// One bytecode shard, padded to occupy whole cache lines by itself.
///
/// An LRU `get` reorders recency on every read, so even a cache *hit* writes to the shard's
/// lock and map header. At the measured 88 bytes / align 8 of `Mutex<LruMap<..>>`, shards
/// packed into a plain slice straddle 64-byte cache-line boundaries: touching shard N's
/// recency state also dirties the line holding shard N+1's lock byte, so the two shards
/// contend on that shared line even though they guard unrelated keys — defeating most of the
/// contention reduction the striping is meant to buy. Padding each element to its own line
/// removes that cross-shard interference. 128 (not 64) matches the alignment `fixed-cache`
/// uses for its buckets, for the same reason: Intel hardware prefetches cache lines in
/// adjacent 128-byte pairs, so a lone 64-byte pad can still be co-fetched with its neighbour.
#[repr(align(128))]
#[derive(Debug)]
struct PaddedShard(Mutex<LruMap<B256, Bytecode, ByLength>>);

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::Bytes;

    fn code(byte: u8) -> Bytecode {
        Bytecode::new_raw(Bytes::from(vec![byte, 0x00]))
    }

    /// A padding fix that silently stops working (e.g. after a dependency bump changes
    /// `LruMap`'s layout) is worse than no padding at all, because the false-sharing it was
    /// meant to prevent returns invisibly. Pin down both properties directly.
    #[test]
    fn padded_shard_occupies_a_full_cache_line() {
        assert!(
            std::mem::size_of::<PaddedShard>() >= 128,
            "shard must be at least one 128-byte line"
        );
        assert_eq!(
            std::mem::align_of::<PaddedShard>(),
            128,
            "alignment, not just size, is what keeps shards from sharing a line"
        );
    }

    #[test]
    fn round_trips_by_hash() {
        let cache = ShardedCodeCache::new(1_024);
        let hash = B256::random();
        assert_eq!(cache.get(&hash), None);
        cache.insert(hash, code(0x60));
        assert_eq!(cache.get(&hash), Some(code(0x60)));
    }

    #[test]
    fn entries_are_independent_across_shards() {
        let cache = ShardedCodeCache::new(1_024);
        // First byte selects the shard, so these land in different shards by construction.
        let mut a = B256::ZERO;
        a.0[0] = 0;
        let mut b = B256::ZERO;
        b.0[0] = 1;

        cache.insert(a, code(0xaa));
        cache.insert(b, code(0xbb));
        assert_eq!(cache.get(&a), Some(code(0xaa)));
        assert_eq!(cache.get(&b), Some(code(0xbb)));
    }

    #[test]
    fn tiny_budget_still_caches() {
        // Fewer requested entries than shards must not produce zero-capacity shards,
        // which would silently drop every insert.
        let cache = ShardedCodeCache::new(1);
        let hash = B256::random();
        cache.insert(hash, code(0x5b));
        assert_eq!(cache.get(&hash), Some(code(0x5b)));
    }

    #[test]
    fn evicts_within_a_shard_at_capacity() {
        let cache = ShardedCodeCache::new(SHARDS as u32); // exactly one entry per shard
        let mut first = B256::ZERO;
        first.0[0] = 7;
        first.0[31] = 1;
        let mut second = B256::ZERO;
        second.0[0] = 7;
        second.0[31] = 2;

        cache.insert(first, code(0x01));
        cache.insert(second, code(0x02));
        assert_eq!(cache.get(&second), Some(code(0x02)));
        assert_eq!(cache.get(&first), None, "one-entry shard must have evicted the first");
    }
}
