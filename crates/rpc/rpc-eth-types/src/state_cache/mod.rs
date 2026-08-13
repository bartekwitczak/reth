//! Experimental same-head semantic state cache for `eth_call`-family RPCs.
//!
//! See `docs/2026-07-15-same-head-state-cache-shadow-design.md` in the parent
//! project for the full design. Summary: every non-pending call is already
//! resolved to an exact block hash; calls whose hash matches the currently
//! published cache generation share a read-through cache of accounts, storage,
//! bytecode, and block hashes. `shadow` mode fills and verifies but always
//! serves provider values; `serve` mode serves cache hits.

pub mod code_cache;
pub mod config;
pub mod generation;
pub mod metrics;
pub mod provider;
pub mod task;

pub use code_cache::ShardedCodeCache;
pub use config::{RpcStateCacheConfig, StateCacheMode};
pub use generation::{Generation, PublishCause, RpcStateCacheHandle};
pub use metrics::{CallTally, ReadKind, StateCacheMetrics, StateCacheStats};
pub use provider::RpcCachedStateProvider;
pub use task::state_cache_new_heads_task;
