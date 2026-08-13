//! Prometheus metrics and test-readable counters for the RPC state cache.

use metrics::{Counter, Gauge, Histogram};
use reth_metrics::Metrics;
use std::{
    cell::Cell,
    sync::atomic::{AtomicU64, Ordering},
};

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

impl ReadKind {
    /// Every kind, in [`Self::index`] order.
    pub(crate) const ALL: [Self; 4] = [Self::Account, Self::Storage, Self::Code, Self::BlockHash];

    /// Dense index into the array-backed per-call tally.
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Account => 0,
            Self::Storage => 1,
            Self::Code => 2,
            Self::BlockHash => 3,
        }
    }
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
    /// The hit counter for the given kind.
    pub const fn counter_hit(&self, kind: ReadKind) -> &Counter {
        match kind {
            ReadKind::Account => &self.account_hits_total,
            ReadKind::Storage => &self.storage_hits_total,
            ReadKind::Code => &self.code_hits_total,
            ReadKind::BlockHash => &self.block_hash_hits_total,
        }
    }

    /// The miss counter for the given kind.
    pub const fn counter_miss(&self, kind: ReadKind) -> &Counter {
        match kind {
            ReadKind::Account => &self.account_misses_total,
            ReadKind::Storage => &self.storage_misses_total,
            ReadKind::Code => &self.code_misses_total,
            ReadKind::BlockHash => &self.block_hash_misses_total,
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
    /// The hit counter for the given kind.
    pub const fn counter_hit(&self, kind: ReadKind) -> &AtomicU64 {
        match kind {
            ReadKind::Account => &self.account_hits,
            ReadKind::Storage => &self.storage_hits,
            ReadKind::Code => &self.code_hits,
            ReadKind::BlockHash => &self.block_hash_hits,
        }
    }

    /// The miss counter for the given kind.
    pub const fn counter_miss(&self, kind: ReadKind) -> &AtomicU64 {
        match kind {
            ReadKind::Account => &self.account_misses,
            ReadKind::Storage => &self.storage_misses,
            ReadKind::Code => &self.code_misses,
            ReadKind::BlockHash => &self.block_hash_misses,
        }
    }
}

/// Per-call hit/miss accumulator.
///
/// [`StateCacheMetrics`] and [`StateCacheStats`] are single instances shared by every worker
/// thread, so a counter incremented per state read turns one cache line into a machine-wide
/// serialization point — the line must be taken exclusively by each core in turn, which caps
/// throughput at a level that does not improve with more cores. A call counts into
/// thread-local cells and publishes once, trading ~300 shared writes per call for at most 16.
///
/// Not `Sync`: a call runs on one blocking thread and its provider wrapper is never shared.
#[derive(Debug, Default)]
pub struct CallTally {
    hits: [Cell<u64>; 4],
    misses: [Cell<u64>; 4],
    /// Absent-account observations this call cached. No `StateCacheStats` equivalent exists —
    /// this drains to Prometheus only. A plain field rather than a fourth `ReadKind`-indexed
    /// array: the three observation counters below don't share a kind axis with each other,
    /// so forcing them into an array would buy uniformity at the cost of clarity.
    account_negative: Cell<u64>,
    /// Zero-storage observations this call cached.
    storage_zero: Cell<u64>,
    /// Absent-bytecode observations this call cached.
    code_negative: Cell<u64>,
}

impl CallTally {
    /// Counts a cache hit for `kind`.
    #[inline]
    pub fn record_hit(&self, kind: ReadKind) {
        let cell = &self.hits[kind.index()];
        cell.set(cell.get() + 1);
    }

    /// Counts a cache miss for `kind`.
    #[inline]
    pub fn record_miss(&self, kind: ReadKind) {
        let cell = &self.misses[kind.index()];
        cell.set(cell.get() + 1);
    }

    /// Counts an absent-account observation cached this call.
    #[inline]
    pub fn record_account_negative(&self) {
        self.account_negative.set(self.account_negative.get() + 1);
    }

    /// Counts a zero-storage observation cached this call.
    #[inline]
    pub fn record_storage_zero(&self) {
        self.storage_zero.set(self.storage_zero.get() + 1);
    }

    /// Counts an absent-bytecode observation cached this call.
    #[inline]
    pub fn record_code_negative(&self) {
        self.code_negative.set(self.code_negative.get() + 1);
    }

    /// Publishes the tally to the shared counters and resets it to zero.
    ///
    /// Resetting keeps this idempotent, so a caller that flushes early does not double-count
    /// when the call's `Drop` flushes again. Zero counts are skipped: `increment(0)` is still
    /// a write to a contended line.
    pub fn drain_into(&self, metrics: &StateCacheMetrics, stats: &StateCacheStats) {
        for kind in ReadKind::ALL {
            let hits = self.hits[kind.index()].replace(0);
            if hits > 0 {
                metrics.counter_hit(kind).increment(hits);
                stats.counter_hit(kind).fetch_add(hits, Ordering::Relaxed);
            }
            let misses = self.misses[kind.index()].replace(0);
            if misses > 0 {
                metrics.counter_miss(kind).increment(misses);
                stats.counter_miss(kind).fetch_add(misses, Ordering::Relaxed);
            }
        }

        let account_negative = self.account_negative.replace(0);
        if account_negative > 0 {
            metrics.account_negative_total.increment(account_negative);
        }
        let storage_zero = self.storage_zero.replace(0);
        if storage_zero > 0 {
            metrics.storage_zero_total.increment(storage_zero);
        }
        let code_negative = self.code_negative.replace(0);
        if code_negative > 0 {
            metrics.code_negative_total.increment(code_negative);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn stats_counters_are_addressed_by_kind() {
        let stats = StateCacheStats::default();
        stats.counter_hit(ReadKind::Account).fetch_add(1, Ordering::Relaxed);
        stats.counter_hit(ReadKind::Storage).fetch_add(1, Ordering::Relaxed);
        stats.counter_miss(ReadKind::Storage).fetch_add(1, Ordering::Relaxed);
        stats.counter_miss(ReadKind::Code).fetch_add(1, Ordering::Relaxed);
        stats.counter_hit(ReadKind::BlockHash).fetch_add(1, Ordering::Relaxed);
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
        metrics.counter_hit(ReadKind::Account).increment(1);
        metrics.counter_miss(ReadKind::Code).increment(1);
        metrics.duration_histogram(ReadKind::Storage).record(0.001);
    }

    #[test]
    fn tally_batches_writes_and_drains_once() {
        let metrics = StateCacheMetrics::default();
        let stats = StateCacheStats::default();
        let tally = CallTally::default();

        for _ in 0..3 {
            tally.record_hit(ReadKind::Storage);
        }
        tally.record_miss(ReadKind::Account);

        assert_eq!(
            stats.storage_hits.load(Ordering::Relaxed),
            0,
            "the whole point is that reads do not touch shared counters"
        );

        tally.drain_into(&metrics, &stats);
        assert_eq!(stats.storage_hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.account_misses.load(Ordering::Relaxed), 1);

        // Draining resets, so an early flush followed by the Drop flush cannot double-count.
        tally.drain_into(&metrics, &stats);
        assert_eq!(stats.storage_hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.account_misses.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn tally_batches_negative_observations_and_drains_once() {
        // These three counters have no `StateCacheStats` twin (they're Prometheus-only), so
        // proving they publish requires reading Prometheus itself via a local recorder rather
        // than the `AtomicU64` trick the other `CallTally` test uses.
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        recorder.install().expect("no recorder installed yet in this test process");

        let metrics = StateCacheMetrics::default();
        let stats = StateCacheStats::default();
        let tally = CallTally::default();

        for _ in 0..2 {
            tally.record_account_negative();
        }
        tally.record_storage_zero();
        tally.record_code_negative();

        // `Snapshotter::snapshot` swaps every counter it reads back to zero, so all three
        // must be read from one snapshot — reading them one call at a time would zero the
        // later ones as a side effect of reading the first.
        let counter_values = |suffix_values: &[(&str, u64)]| {
            let snapshot = snapshotter.snapshot().into_vec();
            for &(suffix, expected) in suffix_values {
                let got = snapshot
                    .iter()
                    .find_map(|(key, _, _, value)| {
                        (key.key().name().ends_with(suffix)).then_some(value).and_then(|value| {
                            match value {
                                DebugValue::Counter(v) => Some(*v),
                                _ => None,
                            }
                        })
                    })
                    .unwrap_or(0);
                assert_eq!(got, expected, "counter ending in {suffix}");
            }
        };

        tally.drain_into(&metrics, &stats);
        counter_values(&[
            ("account_negative_total", 2),
            ("storage_zero_total", 1),
            ("code_negative_total", 1),
        ]);

        // The snapshot above already swapped the recorder-side counters back to zero, so a
        // second drain that (incorrectly) re-incremented would show up in this read even
        // though the tally itself was already reset by the first `drain_into`.
        tally.drain_into(&metrics, &stats);
        counter_values(&[
            ("account_negative_total", 0),
            ("storage_zero_total", 0),
            ("code_negative_total", 0),
        ]);
    }
}
