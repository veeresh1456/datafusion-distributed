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

use arrow_select::dictionary::garbage_collect_any_dictionary;
use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, RecordBatch, RecordBatchOptions, UInt64Array,
};
use datafusion::arrow::compute::{concat_batches, take};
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

/// A column whose buffers hold more than this many times its own rows' bytes is copied into buffers
/// of its own before it leaves a producer: a slice of a repartitioned batch, or of a wide batch cut
/// here, keeps its parent's buffers alive, and Flight would encode a view array's whole buffers.
const MAX_PINNED_RATIO: usize = 2;

/// The bytes of each of `head`'s output batches: the producer's partitioning budget, one per input
/// partition, divided among its outputs and capped at [MAX_MESSAGE_BYTES]. A task's outputs then
/// hold at most that budget in half-built batches, however many consumer tasks there are.
pub(crate) fn message_bytes(head: &Arc<dyn ExecutionPlan>) -> usize {
    let outputs = head.output_partitioning().partition_count().max(1);
    let inputs = head.children().first().map_or(outputs, |input| {
        input.output_partitioning().partition_count()
    });
    message_bytes_for(inputs, outputs)
}

/// [message_bytes] of a head with `inputs` input partitions and `outputs` outputs.
pub(crate) fn message_bytes_for(inputs: usize, outputs: usize) -> usize {
    (PARTITIONING_BYTES_PER_INPUT.saturating_mul(inputs) / outputs.max(1))
        .clamp(1, MAX_MESSAGE_BYTES)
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
    /// A producer's outputs leave as batches of their own (`compacted`).
    compact: bool,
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
            compact: false,
        }
    }

    /// A producer's outputs: each batch leaves holding only its own rows' bytes, so the consumer on
    /// the same node holds and reserves what it receives, and Flight encodes only those bytes.
    pub(crate) fn compacting(mut self) -> Self {
        self.compact = true;
        self
    }

    fn push(&mut self, batch: RecordBatch) -> Result<()> {
        // A producer copies a batch that pins its parent before reserving it, so what it holds is
        // what it reserves; a wide batch's slices are compacted again as they leave.
        let batch = if self.compact {
            compacted(batch)?
        } else {
            batch
        };
        let (rows, bytes) = (batch.num_rows(), batch_bytes(&batch));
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

/// The bytes `batch`'s own rows hold. DataFusion cuts a hash or range repartition's outputs as
/// slices of one reordered batch, and `get_array_memory_size` counts a slice's whole parent
/// buffers: every output of an input batch would reserve the whole batch.
pub(crate) fn batch_bytes(batch: &RecordBatch) -> usize {
    batch
        .columns()
        .iter()
        .map(|column| array_bytes(column.as_ref()))
        .sum()
}

/// `batch` with each column that pins more than [MAX_PINNED_RATIO] times its own bytes copied into
/// buffers of its own: dictionaries keep only the values their keys use, view arrays only the bytes
/// their views point at, and other arrays only their rows. A compact column passes as it is.
pub(crate) fn compacted(batch: RecordBatch) -> Result<RecordBatch> {
    let (schema, columns, rows) = batch.into_parts();
    let columns = columns
        .into_iter()
        .map(compact_column)
        .collect::<Result<Vec<_>>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    Ok(RecordBatch::try_new_with_options(
        schema, columns, &options,
    )?)
}

fn compact_column(array: ArrayRef) -> Result<ArrayRef> {
    // A dictionary keeps only the values its keys use, always: Flight sends every value with it.
    if let Some(dictionary) = array.as_any_dictionary_opt() {
        return Ok(garbage_collect_any_dictionary(dictionary)?);
    }
    let own = array_bytes(array.as_ref()).max(1);
    if array.get_array_memory_size() <= own.saturating_mul(MAX_PINNED_RATIO) {
        return Ok(array);
    }
    if let Some(strings) = array.as_string_view_opt() {
        return Ok(Arc::new(strings.gc()));
    }
    if let Some(bytes) = array.as_binary_view_opt() {
        return Ok(Arc::new(bytes.gc()));
    }
    let rows = UInt64Array::from_iter_values(0..array.len() as u64);
    Ok(take(array.as_ref(), &rows, None)?)
}

/// A view array's views and the bytes they point at past the inline ones (a slice keeps every
/// data buffer of its parent); any other array's sliced buffers (`get_slice_memory_size`).
fn array_bytes(array: &dyn Array) -> usize {
    let views = array.len() * size_of::<u128>();
    if let Some(strings) = array.as_string_view_opt() {
        return views + strings.total_buffer_bytes_used();
    }
    if let Some(bytes) = array.as_binary_view_opt() {
        return views + bytes.total_buffer_bytes_used();
    }
    array
        .to_data()
        .get_slice_memory_size()
        .unwrap_or_else(|_| array.get_array_memory_size())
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
                if this.compact {
                    return Poll::Ready(Some(compacted(batch)));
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

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, UnboundedMemoryPool};
    use datafusion::physical_expr::Partitioning;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::prelude::SessionContext;

    /// `rows` rows from `first` on: an id and a `width`-byte string.
    fn wide(first: i64, rows: usize, width: usize) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("s", DataType::Utf8, false),
        ]));
        let ids = Int64Array::from_iter_values(first..first + rows as i64);
        let strings = StringArray::from_iter_values((0..rows).map(|_| "x".repeat(width)));
        RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(strings)]).unwrap()
    }

    /// The uncoalesced head passes each input batch's rows for an output through as one batch:
    /// two input batches over four outputs give eight. DataFusion's coalescer would give four
    /// (and hold them half-built); a coalescer emitting row by row would give 64. Either means a
    /// DataFusion or arrow upgrade broke `uncoalesced`.
    #[tokio::test]
    async fn an_uncoalesced_head_passes_each_input_batchs_rows_through_as_one_batch() {
        let batches = vec![wide(0, 32, 8), wide(32, 32, 8)];
        let schema = batches[0].schema();
        let input =
            MemorySourceConfig::try_new_exec(&[batches], Arc::clone(&schema), None).unwrap();
        let hash = Partitioning::Hash(vec![col("id", &schema).unwrap()], 4);
        let head = RepartitionExec::try_new(input, hash).unwrap();
        let head = uncoalesced(Arc::new(head)).unwrap();
        let ctx = SessionContext::new().task_ctx();
        let mut outputs = 0;
        let mut rows = 0;
        for partition in 0..4 {
            let mut stream = head.execute(partition, Arc::clone(&ctx)).unwrap();
            while let Some(batch) = stream.next().await {
                outputs += 1;
                rows += batch.unwrap().num_rows();
            }
        }
        assert_eq!((outputs, rows), (8, 64));
    }

    /// Slices of one parent batch are measured by their own rows: ten 10-row slices of 10 KiB
    /// rows, at 64 KiB a message, go out as two messages each (6 and 4 rows). Measured by their
    /// parent (1 MiB) they would go out a row a message, and each would reserve the parent.
    #[tokio::test]
    async fn slices_are_cut_and_reserved_by_their_own_bytes() {
        let parent = wide(0, 100, 10 * 1024);
        let slices: Vec<_> = (0..10).map(|i| Ok(parent.slice(i * 10, 10))).collect();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            parent.schema(),
            futures::stream::iter(slices),
        ));
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let reservation = MemoryConsumer::new("test").register(&pool);
        let mut batches = ShuffleBatches::new(input, 64 * 1024, 8192, reservation);
        let mut messages = 0;
        let mut rows = 0;
        while let Some(batch) = batches.next().await {
            let batch = batch.unwrap();
            messages += 1;
            rows += batch.num_rows();
            assert!(pool.reserved() < 2 * 10 * 10 * 1024, "{}", pool.reserved());
        }
        assert_eq!((messages, rows), (20, 100));
        assert_eq!(pool.reserved(), 0);
    }

    /// A producer's outputs leave holding their own rows, not the parent a repartition sliced them
    /// from: a same-node consumer would otherwise hold, and reserve, the whole parent per slice.
    #[tokio::test]
    async fn a_producers_slices_leave_holding_only_their_own_rows() {
        let parent = wide(0, 100, 10 * 1024);
        let parent_bytes = parent.get_array_memory_size();
        let slices: Vec<_> = (0..10).map(|i| Ok(parent.slice(i * 10, 10))).collect();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            parent.schema(),
            futures::stream::iter(slices),
        ));
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let reservation = MemoryConsumer::new("test").register(&pool);
        let mut batches = ShuffleBatches::new(input, 64 * 1024, 8192, reservation).compacting();
        let mut rows = 0;
        while let Some(batch) = batches.next().await {
            let batch = batch.unwrap();
            rows += batch.num_rows();
            let held = batch.get_array_memory_size();
            assert!(held < parent_bytes / 4, "{held}");
        }
        assert_eq!(rows, 100);
    }
}
