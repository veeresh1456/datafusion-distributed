//! A producer task's bound on the bytes its shuffle head holds queued for outputs a consumer
//! stream reads, set only for a shuffle whose every consumer reads all its partitions to their end
//! at once ([NetworkShuffleExec::with_bounded_producer](crate::NetworkShuffleExec)).
//!
//! Why: the head's per-output queues are unbounded and fed by its input tasks, so nothing upstream
//! of them sees the consumer's backpressure; a keyed write's source shuffle held 4.6-5.6 GB a node
//! that could not spill (wynd-db merge-scale-small, review-l).
//!
//! An input task queues a whole input batch, then, if the read outputs hold more than the bound,
//! waits before it pulls the next: one batch larger than the bound still passes. The wait is
//! woken only when a consumer takes a counted batch or an output's stream is dropped (its queued
//! batches go with it), or when an input task that found room or ended passes its turn on; it is
//! dropped with the head's tasks when the statement fails or is cancelled. It never waits for
//! memory or a timer. A queued batch of an output no stream reads yet is not counted: that output
//! may be read only after the others end, so it keeps the unbounded queue with spill on refusal.
//! Peers: Trino's `sink.max-buffer-size` and Velox's `max_page_partitioning_buffer_size`, where a
//! producer adds its page and then blocks while its task's buffer is past the limit.

use crate::DistributedConfig;
use datafusion::common::Result;
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::MemoryLimit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::sync::Notify;

/// The bytes one task may hold in a shuffle's buffers, producer or consumer: one partition's part
/// of its memory pool (the query's share over the cores), or the configured buffer budget for a
/// pool without a limit. Peer: Spark's `spark.reducer.maxSizeInFlight`, one budget per task.
pub(crate) fn task_buffer_bytes(ctx: &TaskContext) -> Result<usize> {
    Ok(match ctx.memory_pool().memory_limit() {
        MemoryLimit::Finite(bytes) => bytes / ctx.session_config().target_partitions().max(1),
        MemoryLimit::Infinite | MemoryLimit::Unknown => {
            DistributedConfig::from_session_config(ctx.session_config())?
                .worker_connection_buffer_budget_bytes
        }
    })
}

/// Tests: told each time an input task starts waiting on a bound (nextest runs each test in a
/// process of its own).
#[cfg(test)]
pub(crate) static WAITING: Notify = Notify::const_new();

pub(crate) struct Bound {
    limit: usize,
    queued: AtomicUsize,
    /// Whether each output has a consumer stream.
    read: Box<[AtomicBool]>,
    turn: Notify,
}

impl Bound {
    pub(crate) fn new(limit: usize, outputs: usize) -> Self {
        Self {
            limit,
            queued: AtomicUsize::new(0),
            read: (0..outputs).map(|_| AtomicBool::new(false)).collect(),
            turn: Notify::new(),
        }
    }

    /// `output` has a consumer stream: its batches queued from now on count.
    pub(crate) fn mark_read(&self, output: usize) {
        if let Some(read) = self.read.get(output) {
            read.store(true, Ordering::Release);
        }
    }

    /// Counts `bytes` queued for `output` until the returned guard drops, if a stream reads it.
    pub(crate) fn queue(self: &Arc<Self>, output: usize, bytes: usize) -> Option<Queued> {
        let read = self.read.get(output)?.load(Ordering::Acquire);
        if !read {
            return None;
        }
        self.queued.fetch_add(bytes, Ordering::AcqRel);
        Some(Queued {
            bound: Arc::clone(self),
            bytes,
        })
    }

    fn has_room(&self) -> bool {
        self.queued.load(Ordering::Acquire) <= self.limit
    }

    /// After an input task queued a batch: waits while the read outputs hold more than the bound,
    /// else lets the next waiting task go.
    pub(crate) async fn after_queueing(&self) {
        if self.has_room() {
            self.turn.notify_one();
            return;
        }
        loop {
            let turn = self.turn.notified();
            let mut turn = std::pin::pin!(turn);
            turn.as_mut().enable();
            if self.has_room() {
                return;
            }
            #[cfg(test)]
            WAITING.notify_one();
            turn.await;
        }
    }
}

/// A queued batch's bytes, counted against the bound until the batch leaves its queue or the queue
/// is dropped.
pub(crate) struct Queued {
    bound: Arc<Bound>,
    bytes: usize,
}

impl Drop for Queued {
    fn drop(&mut self) {
        let before = self.bound.queued.fetch_sub(self.bytes, Ordering::AcqRel);
        if before.saturating_sub(self.bytes) <= self.bound.limit {
            self.bound.turn.notify_one();
        }
    }
}

/// Passes an input task's turn on when it ends, however it ends, so a task waiting for room it
/// left is not stranded.
pub(crate) struct Turn(pub(crate) Arc<Bound>);

impl Drop for Turn {
    fn drop(&mut self) {
        self.0.turn.notify_one();
    }
}
