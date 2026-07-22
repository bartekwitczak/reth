//! Prometheus metrics and test-readable counters for the RPC state cache.

use metrics::{Counter, Gauge, Histogram};
use reth_metrics::Metrics;
use std::sync::atomic::{AtomicU64, Ordering};

/// The kind of state value being read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadKind {
    /// Account info (`basic_account`).
    Account,
    /// Storage slot value.
    Storage,
    /// Bytecode by code hash.
    Code,
    /// Block hash by number (`BLOCKHASH`).
    BlockHash,
}

/// Prometheus metrics for the RPC state cache.
#[derive(Metrics, Clone)]
#[metrics(scope = "rpc.state_cache")]
pub struct StateCacheMetrics {
    /// Requests that pinned the current generation.
    pub requests_pinned_total: Counter,
    /// Requests bypassed: block selector had no exact hash (pending/unresolved).
    pub requests_bypass_no_hash_total: Counter,
    /// Requests bypassed: resolved hash did not match the published generation.
    pub requests_bypass_head_mismatch_total: Counter,
    /// Generations published from canonical commits.
    pub generations_published_commit_total: Counter,
    /// Generations published from reorgs.
    pub generations_published_reorg_total: Counter,
    /// Generations currently alive (published or pinned by in-flight calls).
    pub generations_alive: Gauge,
    /// Account cache hits (shadow: would-be hits).
    pub account_hits_total: Counter,
    /// Account cache misses.
    pub account_misses_total: Counter,
    /// Storage cache hits (shadow: would-be hits).
    pub storage_hits_total: Counter,
    /// Storage cache misses.
    pub storage_misses_total: Counter,
    /// Bytecode cache hits (global LRU or generation; shadow: would-be hits).
    pub code_hits_total: Counter,
    /// Bytecode cache misses.
    pub code_misses_total: Counter,
    /// Block-hash cache hits (shadow: would-be hits).
    pub block_hash_hits_total: Counter,
    /// Block-hash cache misses.
    pub block_hash_misses_total: Counter,
    /// Shadow-mode verification mismatches. MUST stay zero.
    pub shadow_mismatches_total: Counter,
    /// Absent-account observations cached.
    pub account_negative_total: Counter,
    /// Zero-storage observations cached.
    pub storage_zero_total: Counter,
    /// Absent-bytecode observations cached (generation-scoped).
    pub code_negative_total: Counter,
    /// Sampled provider read duration for accounts.
    pub account_read_duration_seconds: Histogram,
    /// Sampled provider read duration for storage.
    pub storage_read_duration_seconds: Histogram,
    /// Sampled provider read duration for bytecode.
    pub code_read_duration_seconds: Histogram,
    /// Sampled provider read duration for block hashes.
    pub block_hash_read_duration_seconds: Histogram,
    /// Total state reads per call.
    pub call_reads: Histogram,
    /// Distinct accounts touched per call.
    pub call_distinct_accounts: Histogram,
    /// Distinct storage slots touched per call.
    pub call_distinct_storage_slots: Histogram,
    /// Estimated provider-time share of call wall time (0..=1).
    pub call_provider_time_share: Histogram,
    /// Calls whose distinct-key tracking hit its cap (distinct counts undercounted).
    pub call_distinct_overflow_total: Counter,
}

impl StateCacheMetrics {
    /// Records a cache hit for the given kind.
    pub fn record_hit(&self, kind: ReadKind) {
        match kind {
            ReadKind::Account => self.account_hits_total.increment(1),
            ReadKind::Storage => self.storage_hits_total.increment(1),
            ReadKind::Code => self.code_hits_total.increment(1),
            ReadKind::BlockHash => self.block_hash_hits_total.increment(1),
        }
    }

    /// Records a cache miss for the given kind.
    pub fn record_miss(&self, kind: ReadKind) {
        match kind {
            ReadKind::Account => self.account_misses_total.increment(1),
            ReadKind::Storage => self.storage_misses_total.increment(1),
            ReadKind::Code => self.code_misses_total.increment(1),
            ReadKind::BlockHash => self.block_hash_misses_total.increment(1),
        }
    }

    /// Returns the sampled provider-read duration histogram for the given kind.
    pub const fn duration_histogram(&self, kind: ReadKind) -> &Histogram {
        match kind {
            ReadKind::Account => &self.account_read_duration_seconds,
            ReadKind::Storage => &self.storage_read_duration_seconds,
            ReadKind::Code => &self.code_read_duration_seconds,
            ReadKind::BlockHash => &self.block_hash_read_duration_seconds,
        }
    }
}

/// Test-readable counters maintained alongside the Prometheus metrics
/// (`metrics::Counter` is write-only, so tests assert against these).
#[derive(Debug, Default)]
pub struct StateCacheStats {
    /// Requests that pinned a generation.
    pub pinned: AtomicU64,
    /// Requests bypassed for lack of an exact hash.
    pub bypass_no_hash: AtomicU64,
    /// Requests bypassed on generation hash mismatch.
    pub bypass_head_mismatch: AtomicU64,
    /// Shadow verification mismatches.
    pub shadow_mismatches: AtomicU64,
    /// Account hits.
    pub account_hits: AtomicU64,
    /// Account misses.
    pub account_misses: AtomicU64,
    /// Storage hits.
    pub storage_hits: AtomicU64,
    /// Storage misses.
    pub storage_misses: AtomicU64,
    /// Code hits.
    pub code_hits: AtomicU64,
    /// Code misses.
    pub code_misses: AtomicU64,
    /// Block-hash hits.
    pub block_hash_hits: AtomicU64,
    /// Block-hash misses.
    pub block_hash_misses: AtomicU64,
}

impl StateCacheStats {
    /// Records a hit for the given kind.
    pub fn record_hit(&self, kind: ReadKind) {
        let counter = match kind {
            ReadKind::Account => &self.account_hits,
            ReadKind::Storage => &self.storage_hits,
            ReadKind::Code => &self.code_hits,
            ReadKind::BlockHash => &self.block_hash_hits,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a miss for the given kind.
    pub fn record_miss(&self, kind: ReadKind) {
        let counter = match kind {
            ReadKind::Account => &self.account_misses,
            ReadKind::Storage => &self.storage_misses,
            ReadKind::Code => &self.code_misses,
            ReadKind::BlockHash => &self.block_hash_misses,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn stats_record_by_kind() {
        let stats = StateCacheStats::default();
        stats.record_hit(ReadKind::Account);
        stats.record_hit(ReadKind::Storage);
        stats.record_miss(ReadKind::Storage);
        stats.record_miss(ReadKind::Code);
        stats.record_hit(ReadKind::BlockHash);
        assert_eq!(stats.account_hits.load(Ordering::Relaxed), 1);
        assert_eq!(stats.storage_hits.load(Ordering::Relaxed), 1);
        assert_eq!(stats.storage_misses.load(Ordering::Relaxed), 1);
        assert_eq!(stats.code_misses.load(Ordering::Relaxed), 1);
        assert_eq!(stats.block_hash_hits.load(Ordering::Relaxed), 1);
        assert_eq!(stats.account_misses.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn metrics_construct_and_record() {
        let metrics = StateCacheMetrics::default();
        metrics.record_hit(ReadKind::Account);
        metrics.record_miss(ReadKind::Code);
        metrics.duration_histogram(ReadKind::Storage).record(0.001);
    }
}
