//! Environment-variable configuration for the RPC state cache.

use std::str::FromStr;

/// Env var selecting the cache mode: `off` | `shadow` | `serve`.
pub const MODE_ENV: &str = "RETH_RPC_STATE_CACHE_MODE";
/// Env var for the per-generation byte budget.
pub const BYTES_ENV: &str = "RETH_RPC_STATE_CACHE_BYTES";
/// Env var for the max entries in the global positive-bytecode LRU.
pub const CODE_ENTRIES_ENV: &str = "RETH_RPC_STATE_CACHE_CODE_ENTRIES";
/// Env var for the provider-read timing sample rate (time 1 in N reads).
pub const TIMING_SAMPLE_ENV: &str = "RETH_RPC_STATE_CACHE_TIMING_SAMPLE";
/// Env var enabling per-call diagnostic instrumentation: `1`, `true`, or `yes`.
pub const DEBUG_ENV: &str = "RETH_RPC_STATE_CACHE_DEBUG";

/// Operating mode of the RPC state cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StateCacheMode {
    /// Cache disabled entirely; requests take the unmodified path.
    Off,
    /// Fill and verify against the provider, but always serve provider values.
    Shadow,
    /// Serve cache hits; fill on miss.
    #[default]
    Serve,
}

impl FromStr for StateCacheMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "shadow" => Ok(Self::Shadow),
            "serve" => Ok(Self::Serve),
            other => Err(format!("invalid state cache mode: {other}")),
        }
    }
}

/// Runtime configuration for the RPC state cache, read from environment variables.
#[derive(Debug, Clone)]
pub struct RpcStateCacheConfig {
    /// Operating mode.
    pub mode: StateCacheMode,
    /// Byte budget passed to `ExecutionCache::new` for each generation.
    pub generation_bytes: usize,
    /// Target total entry budget for the sharded positive-bytecode LRU. The cache divides
    /// this evenly across its shards, rounding down to a multiple of the shard count, with a
    /// minimum of one entry per shard — so the effective cap can exceed this value for small
    /// budgets and round down for ones that don't divide evenly.
    pub code_lru_entries: u32,
    /// Time 1 in N provider reads (>= 1).
    pub timing_sample_rate: u64,
    /// Whether to collect per-call diagnostics: distinct-key tracking and provider-read
    /// timing. Off by default — it costs a hash-set insert on every state read and a clock
    /// read on sampled reads, which is worth paying while measuring and not otherwise.
    pub debug: bool,
}

impl Default for RpcStateCacheConfig {
    fn default() -> Self {
        Self {
            mode: StateCacheMode::Serve,
            generation_bytes: 4 * 1024 * 1024 * 1024,
            code_lru_entries: 32_768,
            timing_sample_rate: 16,
            debug: false,
        }
    }
}

impl RpcStateCacheConfig {
    /// Reads configuration from process environment variables.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Reads configuration through an injectable lookup (testable without env mutation).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let mut cfg = Self::default();
        if let Some(raw) = get(MODE_ENV) {
            match raw.parse() {
                Ok(mode) => cfg.mode = mode,
                Err(err) => {
                    tracing::warn!(target: "rpc::state_cache", %err, "ignoring invalid mode")
                }
            }
        }
        if let Some(raw) = get(BYTES_ENV) {
            match raw.parse() {
                Ok(bytes) => cfg.generation_bytes = bytes,
                Err(_) => {
                    tracing::warn!(target: "rpc::state_cache", raw, "ignoring invalid byte budget")
                }
            }
        }
        if let Some(raw) = get(CODE_ENTRIES_ENV) {
            match raw.parse() {
                Ok(entries) => cfg.code_lru_entries = entries,
                Err(_) => {
                    tracing::warn!(target: "rpc::state_cache", raw, "ignoring invalid code entries")
                }
            }
        }
        if let Some(raw) = get(TIMING_SAMPLE_ENV) {
            match raw.parse() {
                Ok(rate) => cfg.timing_sample_rate = rate,
                Err(_) => {
                    tracing::warn!(target: "rpc::state_cache", raw, "ignoring invalid sample rate")
                }
            }
        }
        if let Some(raw) = get(DEBUG_ENV) {
            cfg.debug = matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
        }
        cfg.timing_sample_rate = cfg.timing_sample_rate.max(1);
        cfg
    }

    /// Whether any caching machinery should be constructed.
    pub const fn enabled(&self) -> bool {
        !matches!(self.mode, StateCacheMode::Off)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |key| pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string())
    }

    #[test]
    fn defaults_to_serve_when_unset() {
        let cfg = RpcStateCacheConfig::from_lookup(|_| None);
        assert_eq!(cfg.mode, StateCacheMode::Serve);
        assert_eq!(cfg.generation_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(cfg.code_lru_entries, 32_768);
        assert_eq!(cfg.timing_sample_rate, 16);
        assert!(cfg.enabled());
    }

    #[test]
    fn parses_modes_case_insensitively() {
        for (raw, expected) in [
            ("off", StateCacheMode::Off),
            ("Shadow", StateCacheMode::Shadow),
            ("SERVE", StateCacheMode::Serve),
        ] {
            let cfg = RpcStateCacheConfig::from_lookup(lookup(&[(MODE_ENV, raw)]));
            assert_eq!(cfg.mode, expected, "raw = {raw}");
        }
        assert!(RpcStateCacheConfig::from_lookup(lookup(&[(MODE_ENV, "shadow")])).enabled());
    }

    #[test]
    fn invalid_values_fall_back_to_defaults() {
        let cfg = RpcStateCacheConfig::from_lookup(lookup(&[
            (MODE_ENV, "bogus"),
            (BYTES_ENV, "not-a-number"),
        ]));
        assert_eq!(cfg.mode, StateCacheMode::Serve);
        assert_eq!(cfg.generation_bytes, 4 * 1024 * 1024 * 1024);
    }

    #[test]
    fn debug_is_off_unless_explicitly_enabled() {
        assert!(!RpcStateCacheConfig::from_lookup(|_| None).debug);
        assert!(RpcStateCacheConfig::from_lookup(lookup(&[(DEBUG_ENV, "1")])).debug);
        assert!(RpcStateCacheConfig::from_lookup(lookup(&[(DEBUG_ENV, "true")])).debug);
        assert!(RpcStateCacheConfig::from_lookup(lookup(&[(DEBUG_ENV, "TRUE")])).debug);
        assert!(!RpcStateCacheConfig::from_lookup(lookup(&[(DEBUG_ENV, "0")])).debug);
        assert!(!RpcStateCacheConfig::from_lookup(lookup(&[(DEBUG_ENV, "nonsense")])).debug);
    }

    #[test]
    fn parses_numeric_overrides_and_clamps_sample_rate() {
        let cfg = RpcStateCacheConfig::from_lookup(lookup(&[
            (BYTES_ENV, "1048576"),
            (CODE_ENTRIES_ENV, "128"),
            (TIMING_SAMPLE_ENV, "0"),
        ]));
        assert_eq!(cfg.generation_bytes, 1_048_576);
        assert_eq!(cfg.code_lru_entries, 128);
        assert_eq!(cfg.timing_sample_rate, 1, "0 must clamp to 1 to avoid div-by-zero");
    }
}
