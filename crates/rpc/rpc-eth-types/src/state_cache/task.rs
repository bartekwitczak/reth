//! Long-running task that publishes a fresh cache generation on every
//! canonical head change (commit or reorg). Missed/lagged notifications are
//! safe: a stale generation only causes bypasses until the next event lands.

use super::generation::{PublishCause, RpcStateCacheHandle};
use alloy_consensus::BlockHeader;
use futures::{Stream, StreamExt};
use reth_chain_state::CanonStateNotification;
use reth_primitives_traits::NodePrimitives;

/// Consumes canonical state notifications and publishes cache generations.
pub async fn state_cache_new_heads_task<St, N>(handle: RpcStateCacheHandle, mut events: St)
where
    St: Stream<Item = CanonStateNotification<N>> + Unpin,
    N: NodePrimitives,
{
    while let Some(event) = events.next().await {
        let cause = match &event {
            CanonStateNotification::Commit { .. } => PublishCause::Commit,
            CanonStateNotification::Reorg { .. } => PublishCause::Reorg,
        };
        let Some(tip) = event.tip_checked() else {
            // A revert notification can carry an empty committed segment. Keeping
            // the old generation is safe because exact-hash mismatches bypass it.
            tracing::warn!(target: "rpc::state_cache", "skipping empty canonical head segment");
            continue
        };
        handle.publish(tip.hash(), tip.number(), cause);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state_cache::config::{RpcStateCacheConfig, StateCacheMode};
    use alloy_primitives::B256;
    use reth_chain_state::{test_utils::TestCanonStateSubscriptions, CanonStateSubscriptions};
    use reth_execution_types::{Chain, ExecutionOutcome};
    use reth_primitives_traits::RecoveredBlock;
    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    fn test_chain(number: u64, hash: B256) -> Arc<Chain> {
        let mut block: RecoveredBlock<reth_ethereum_primitives::Block> = Default::default();
        block.set_block_number(number);
        block.set_hash(hash);
        Arc::new(Chain::new(vec![block], ExecutionOutcome::default(), BTreeMap::new()))
    }

    #[tokio::test]
    async fn publishes_generation_on_commit_and_reorg() {
        let subscriptions = TestCanonStateSubscriptions::default();
        let handle = RpcStateCacheHandle::new(RpcStateCacheConfig {
            mode: StateCacheMode::Shadow,
            generation_bytes: 1_000,
            code_lru_entries: 4,
            timing_sample_rate: 1,
            debug: false,
        });
        let events = subscriptions.canonical_state_stream();
        let worker = tokio::spawn(state_cache_new_heads_task(handle.clone(), events));

        let head1 = B256::repeat_byte(0x11);
        subscriptions.add_next_commit(test_chain(7, head1));
        wait_for_generation(&handle, head1).await;
        assert_eq!(handle.generation_for(head1).unwrap().head_number, 7);

        let head2 = B256::repeat_byte(0x22);
        subscriptions.add_next_reorg(test_chain(7, head1), test_chain(7, head2));
        wait_for_generation(&handle, head2).await;
        assert!(handle.generation_for(head1).is_none(), "reorged head must not resolve");

        worker.abort();
    }

    async fn wait_for_generation(handle: &RpcStateCacheHandle, hash: B256) {
        for _ in 0..200 {
            if handle.generation_for(hash).is_some() {
                return
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("generation for {hash} was not published");
    }
}
