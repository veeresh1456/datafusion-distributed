//! Shuffle batches bounded by bytes and reserved from the task's memory pool.
//!
//! A producer task's head [RepartitionExec] has one output per consumer partition of every consumer
//! task, and DataFusion's coalescer holds a half-built `batch_size` batch for each, outside the
//! memory pool: with wide rows that grows with the cluster's size. So the producer's head runs
//! without that coalescer, and each output stream coalesces here instead, by bytes as well as
//! rows, to at most [message_bytes] a batch, which is also the most one Flight message carries.
//! The consumer coalesces the messages back to `batch_size` rows per partition, so the operators
//! above a shuffle see the batches they saw before. Peer: Trino's `PagePartitioner`, whose
//! per-destination page is `clamp(driver.max-page-partitioning-buffer-size / partitions, 1,
//! 1 MiB)`.

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use futures::{Stream, StreamExt};
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

/// The most bytes a shuffle batch, and so one Flight message, carries. Peer: Trino's
/// `DEFAULT_MAX_PAGE_SIZE_IN_BYTES`.
const MAX_MESSAGE_BYTES: usize = 1 << 20;

/// The bytes each input partition of a producer may hold in its outputs' batches, shared by the
/// outputs. Peer: Trino's `driver.max-page-partitioning-buffer-size` (32 MB per driver).
const PARTITIONING_BYTES_PER_INPUT: usize = 32 << 20;

/// The bytes of each of `head`'s output batches: the producer's partitioning budget, one per input
/// partition, divided among its outputs and capped at [MAX_MESSAGE_BYTES]. A task's outputs then
/// hold at most that budget in half-built batches, however many consumer tasks there are.
pub(crate) fn message_bytes(head: &Arc<dyn ExecutionPlan>) -> usize {
    let outputs = head.output_partitioning().partition_count().max(1);
    let inputs = head.children().first().map_or(outputs, |input| {
        input.output_partitioning().partition_count()
    });
    (PARTITIONING_BYTES_PER_INPUT.saturating_mul(inputs) / outputs).clamp(1, MAX_MESSAGE_BYTES)
}

/// `head` with DataFusion's per-output coalescer turned off when it is an unordered
/// [RepartitionExec]: a target of one row passes every batch through as it was cut
/// (`LimitedBatchCoalescer` bypasses batches over half its target), and [ShuffleBatches]
/// coalesces them by bytes instead. An order-preserving one has no coalescer.
pub(crate) fn uncoalesced(head: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    let Some(repartition) = head.downcast_ref::<RepartitionExec>() else {
        return Ok(head);
    };
    if repartition.preserve_order() {
        return Ok(head);
    }
    let repartition = RepartitionExec::try_new(
        Arc::clone(repartition.input()),
        repartition.partitioning().clone(),
    )?
    .with_batch_size(1)?;
    Ok(Arc::new(repartition))
}

/// A stream's batches coalesced to at most `bytes` and `rows` each, in order. A batch past `bytes`
/// alone goes out in slices of about `bytes`, one at a time, so it is encoded one slice at a time.
/// The batches it holds are reserved; a refusal fails the stream with the pool's error.
pub(crate) struct ShuffleBatches {
    input: SendableRecordBatchStream,
    bytes: usize,
    rows: usize,
    held: Vec<RecordBatch>,
    held_bytes: usize,
    held_rows: usize,
    /// Batches ready to go, reserved with the held ones until the last of them leaves.
    ready: VecDeque<RecordBatch>,
    reservation: MemoryReservation,
    ended: bool,
}

impl ShuffleBatches {
    pub(crate) fn new(
        input: SendableRecordBatchStream,
        bytes: usize,
        rows: usize,
        reservation: MemoryReservation,
    ) -> Self {
        Self {
            input,
            bytes,
            rows: rows.max(1),
            held: Vec::new(),
            held_bytes: 0,
            held_rows: 0,
            ready: VecDeque::new(),
            reservation,
            ended: false,
        }
    }

    fn push(&mut self, batch: RecordBatch) -> Result<()> {
        let (rows, bytes) = (batch.num_rows(), batch.get_array_memory_size());
        if rows == 0 {
            return Ok(());
        }
        self.reservation.try_grow(bytes)?;
        if self.held_rows + rows > self.rows || self.held_bytes.saturating_add(bytes) > self.bytes {
            self.flush()?;
        }
        if bytes > self.bytes {
            // Sliced by its average row, as arrow-flight splits a batch for a message size; a row
            // wider than `bytes` goes alone.
            let per_slice = (rows.saturating_mul(self.bytes) / bytes).clamp(1, self.rows);
            let mut at = 0;
            while at < rows {
                let n = per_slice.min(rows - at);
                self.ready.push_back(batch.slice(at, n));
                at += n;
            }
            return Ok(());
        }
        self.held.push(batch);
        self.held_rows += rows;
        self.held_bytes += bytes;
        if self.held_rows >= self.rows || self.held_bytes >= self.bytes {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let batch = match self.held.len() {
            0 => return Ok(()),
            1 => self.held.pop(),
            _ => Some(concat_batches(&self.input.schema(), &self.held)?),
        };
        self.held.clear();
        self.held_bytes = 0;
        self.held_rows = 0;
        self.ready.extend(batch);
        Ok(())
    }
}

impl Stream for ShuffleBatches {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(batch) = this.ready.pop_front() {
                if this.ready.is_empty() {
                    this.reservation.resize(this.held_bytes);
                }
                return Poll::Ready(Some(Ok(batch)));
            }
            if this.ended {
                return Poll::Ready(None);
            }
            let pushed = match ready!(this.input.poll_next_unpin(cx)) {
                Some(Ok(batch)) => this.push(batch),
                Some(Err(err)) => Err(err),
                None => {
                    this.ended = true;
                    this.flush()
                }
            };
            if let Err(err) = pushed {
                return Poll::Ready(Some(Err(err)));
            }
        }
    }
}

impl RecordBatchStream for ShuffleBatches {
    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }
}
