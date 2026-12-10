//! The producer head of an unordered hash or range shuffle, swapped in at run time for DataFusion's
//! [RepartitionExec] where a worker builds a task's plan (`TaskData::plan`). The planned and
//! serialized plan keeps the [RepartitionExec], so planning, EXPLAIN and the consumer's
//! [NetworkShuffleExec](crate::NetworkShuffleExec) see it unchanged; this head has the
//! repartition's input as its only child, so the task's metrics still line up with the planned
//! nodes.
//!
//! Why: DataFusion cuts each output of a hash or range repartition as a slice of one reordered
//! batch and reserves every slice at its parent's buffers (`get_array_memory_size`), and the slice
//! keeps the parent alive. In wynd-db's merge-scale-small, 2,088 refusals each asked the same
//! 57,055,856 bytes for slices of a few rows; the shuffle spilled 18.8 GB. Here rows are routed by
//! DataFusion's own [BatchPartitioner], so every row goes to the output it went to before, and
//! each output's rows are copied once into buffers of their own: a batch holds, and reserves, only
//! its rows' bytes. Each output's rows are copied in chunks of at most a shuffle batch's bytes
//! ([message_bytes_for], at most 1 MiB), cut by the input batch's average row as arrow-flight cuts
//! a batch for a message, so the stream sending them never cuts and copies them again.
//!
//! Memory: each input task reserves the bytes of all its outputs' batches for an input batch at
//! once, a single call to the pool per input batch however many outputs there are; each batch
//! carries its part of that reservation and frees it when its output stream hands it on. On a
//! refusal the input batch's outputs are spilled through DataFusion's spill pool, one spill
//! channel per output, as [RepartitionExec] spills, and read back in their turn.
//!
//! Flow: the per-output queues are unbounded, with spill on refusal. A bounded head (a shuffle
//! marked [NetworkShuffleExec::with_bounded_producer](crate::NetworkShuffleExec)) also stops each
//! input task while the outputs that a stream reads hold more than the task's bound ([Bound]).
//! Otherwise nothing here waits: [RepartitionExec] stops an input while every output holds a
//! batch (its gate, private to DataFusion); with as many outputs as a shuffle has one is nearly
//! always empty, so its queues behave the same, but with few outputs this head keeps pulling
//! where [RepartitionExec] would hold. Order-preserving and round-robin heads keep
//! [RepartitionExec] (see [producer_head]).
//!
//! Peers: Trino's `PagePartitioner`, which appends each row to its destination's own page
//! builder, and Velox's `PartitionedOutput`, which copies each destination's rows into a vector
//! of its own.

use crate::common::require_one_child;
use crate::execution_plans::shuffle_bound::{Bound, Queued, Turn, task_buffer_bytes};
use crate::execution_plans::{batch_bytes, message_bytes_for, uncoalesced};
use arrow_select::dictionary::garbage_collect_any_dictionary;
use datafusion::arrow::array::{
    ArrayRef, AsArray, RecordBatch, RecordBatchOptions, UInt32Array, new_null_array,
};
use datafusion::arrow::compute::take_arrays;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt32Type};
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{
    DataFusionError, Result, exec_datafusion_err, internal_datafusion_err, internal_err,
};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, SpillMetrics, Time,
};
use datafusion::physical_plan::repartition::{BatchPartitioner, RepartitionExec};
use datafusion::physical_plan::spill::SpillManager;
use datafusion::physical_plan::spill::spill_pool::{self, SpillPoolSink};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
};
use futures::{Stream, StreamExt};
use std::fmt::{Debug, Formatter};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, ready};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

const NAME: &str = "ShuffleHeadExec";

/// The column of row numbers routed beside the partitioning's key columns.
const ROW_COLUMN: &str = "__shuffle_head_row";

/// `head` as it runs on a worker: an unordered hash or range [RepartitionExec] becomes a
/// [ShuffleHeadExec], `bounded` or not; any other [RepartitionExec] runs without DataFusion's
/// coalescer ([uncoalesced]); any other head as it is.
pub(crate) fn producer_head(
    head: Arc<dyn ExecutionPlan>,
    bounded: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    let Some(repartition) = head.downcast_ref::<RepartitionExec>() else {
        return Ok(head);
    };
    let routed = matches!(
        repartition.partitioning(),
        Partitioning::Hash(..) | Partitioning::Range(_)
    );
    if repartition.preserve_order() || !routed {
        return uncoalesced(head);
    }
    Ok(Arc::new(ShuffleHeadExec::new(repartition, bounded)))
}

pub(crate) struct ShuffleHeadExec {
    input: Arc<dyn ExecutionPlan>,
    partitioning: Partitioning,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    state: Mutex<HeadState>,
    bounded: bool,
}

enum HeadState {
    Idle,
    Started(Started),
    Failed(Arc<DataFusionError>),
}

/// The outputs not executed yet, and the input tasks, aborted when the head and every output
/// stream are dropped.
struct Started {
    queues: Vec<Option<Queue>>,
    tasks: Arc<Vec<SpawnedTask<()>>>,
    bound: Option<Arc<Bound>>,
}

/// One output's batches: in memory or a marker for the next batch of its spill channel.
struct Queue {
    receiver: UnboundedReceiver<Item>,
    spilled: SendableRecordBatchStream,
}

enum Item {
    /// A batch and its part of its input task's reservation, freed when it leaves, and its bytes
    /// counted against a bounded head's bound while it is queued for an output a stream reads.
    Memory(RecordBatch, MemoryReservation, Option<Queued>),
    Spilled,
    Failed(Arc<DataFusionError>),
}

impl ShuffleHeadExec {
    fn new(repartition: &RepartitionExec, bounded: bool) -> Self {
        Self {
            input: Arc::clone(repartition.input()),
            partitioning: repartition.partitioning().clone(),
            properties: Arc::clone(repartition.properties()),
            metrics: ExecutionPlanMetricsSet::new(),
            state: Mutex::new(HeadState::Idle),
            bounded,
        }
    }

    /// Executes every input partition and spawns a task for each, which routes its batches to
    /// every output's queue.
    fn start(&self, context: &Arc<TaskContext>) -> Result<Started> {
        let outputs = self.partitioning.partition_count();
        let spill_manager = SpillManager::new(
            context.runtime_env(),
            SpillMetrics::new(&self.metrics, 0),
            self.input.schema(),
        )
        .with_compression_type(context.session_config().spill_compression());
        let spill_manager = Arc::new(spill_manager);
        let max_file_bytes = context
            .session_config()
            .options()
            .execution
            .max_spill_file_size_bytes
            .get();
        let (mut senders, mut writers, mut queues) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..outputs {
            let (sender, receiver) = unbounded_channel();
            let (writer, spilled) =
                spill_pool::mpsc_channel(max_file_bytes, Arc::clone(&spill_manager));
            senders.push(sender);
            writers.push(writer);
            queues.push(Some(Queue { receiver, spilled }));
        }
        let routing = Routing::try_new(&self.partitioning, &self.input.schema())?;
        let inputs = self.input.output_partitioning().partition_count();
        let chunk_bytes = message_bytes_for(inputs, outputs);
        let bound = match self.bounded {
            true => Some(Arc::new(Bound::new(task_buffer_bytes(context)?, outputs))),
            false => None,
        };
        let mut tasks = Vec::with_capacity(inputs);
        for input in 0..inputs {
            let metrics = InputMetrics::new(input, &self.metrics);
            let timer = metrics.fetch_time.timer();
            let stream = self.input.execute(input, Arc::clone(context))?;
            timer.done();
            let splitter = routing.splitter(metrics.repartition_time.clone(), chunk_bytes)?;
            let outputs = senders
                .iter()
                .zip(&writers)
                .map(|(sender, writer)| Output {
                    queue: Some(sender.clone()),
                    spill: writer.new_sink(),
                })
                .collect();
            let reservation = MemoryConsumer::new(format!("{NAME}[{input}]"))
                .with_can_spill(true)
                .register(context.memory_pool());
            let outputs = Outputs {
                outputs,
                reservation,
                bound: bound.clone(),
            };
            let task = SpawnedTask::spawn(pull(stream, splitter, outputs, metrics));
            tasks.push(SpawnedTask::spawn(finish(task, senders.clone())));
        }
        // The queues end once every input task, and the task waiting on it, has dropped its
        // senders, and each spill channel once every input task has dropped its writer.
        Ok(Started {
            queues,
            tasks: Arc::new(tasks),
            bound,
        })
    }
}

/// The expressions a partitioning routes rows by, if this head routes it.
fn routing_exprs(partitioning: &Partitioning) -> Option<Vec<Arc<dyn PhysicalExpr>>> {
    match partitioning {
        Partitioning::Hash(exprs, _) => Some(exprs.clone()),
        Partitioning::Range(range) => Some(
            range
                .ordering()
                .iter()
                .map(|sort| Arc::clone(&sort.expr))
                .collect(),
        ),
        _ => None,
    }
}

/// What [BatchPartitioner] is given: the key columns at their own positions, a null column for
/// every other one, and each row's number last. [BatchPartitioner] reorders whole batches and
/// cuts each output as a slice; given only the keys and row numbers it copies only those, and the
/// row numbers of each output then copy its rows once (see [owned]).
#[derive(Clone)]
struct Routing {
    partitioning: Partitioning,
    keys: Arc<[bool]>,
    schema: SchemaRef,
}

impl Routing {
    fn try_new(partitioning: &Partitioning, input: &Schema) -> Result<Self> {
        let Some(exprs) = routing_exprs(partitioning) else {
            return internal_err!("{NAME} can't route {partitioning}");
        };
        let mut keys = vec![false; input.fields().len()];
        for column in exprs.iter().flat_map(collect_columns) {
            let Some(key) = keys.get_mut(column.index()) else {
                return internal_err!("{NAME}: {partitioning} reads a column past the input's");
            };
            *key = true;
        }
        let mut fields: Vec<Field> = input
            .fields()
            .iter()
            .zip(&keys)
            .map(|(field, key)| match key {
                true => field.as_ref().clone(),
                false => Field::new(field.name(), DataType::Null, true),
            })
            .collect();
        fields.push(Field::new(ROW_COLUMN, DataType::UInt32, false));
        Ok(Self {
            partitioning: partitioning.clone(),
            keys: keys.into(),
            schema: Arc::new(Schema::new(fields)),
        })
    }

    /// One input task's router, copying each output's rows in chunks of about `chunk_bytes`. A
    /// range partitioner takes its keys' types from the schema (`try_new_range_partitioner`);
    /// `BatchPartitioner::try_new` would take them from the split points and panic on ones it
    /// can't type.
    fn splitter(&self, timer: Time, chunk_bytes: usize) -> Result<Splitter> {
        let partitioner = match &self.partitioning {
            Partitioning::Hash(exprs, outputs) => {
                BatchPartitioner::new_hash_partitioner(exprs.clone(), *outputs, timer.clone())?
            }
            Partitioning::Range(range) => {
                BatchPartitioner::try_new_range_partitioner(range, &self.schema, timer.clone())?
            }
            other => return internal_err!("{NAME} can't route {other}"),
        };
        Ok(Splitter {
            routing: self.clone(),
            partitioner,
            timer,
            chunk_bytes,
        })
    }
}

struct Splitter {
    routing: Routing,
    partitioner: BatchPartitioner,
    timer: Time,
    chunk_bytes: usize,
}

/// One output's rows of an input batch, in buffers of their own, and the bytes they hold.
struct Part {
    output: usize,
    batch: RecordBatch,
    bytes: usize,
}

impl Splitter {
    fn split(&mut self, batch: &RecordBatch) -> Result<Vec<Part>> {
        let rows = batch.num_rows();
        let last = u32::try_from(rows)
            .map_err(|_| internal_datafusion_err!("{NAME}: a batch of {rows} rows"))?;
        let mut columns: Vec<ArrayRef> = batch
            .columns()
            .iter()
            .zip(self.routing.keys.iter())
            .map(|(column, key)| match key {
                true => Arc::clone(column),
                false => new_null_array(&DataType::Null, rows),
            })
            .collect();
        columns.push(Arc::new(UInt32Array::from_iter_values(0..last)));
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        let routed =
            RecordBatch::try_new_with_options(Arc::clone(&self.routing.schema), columns, &options)?;
        let chunk_rows = (rows.saturating_mul(self.chunk_bytes) / batch_bytes(batch).max(1)).max(1);
        let mut parts = Vec::new();
        for routed in self.partitioner.partition_iter(routed)? {
            let (output, routed) = routed?;
            let Some(ids) = routed
                .columns()
                .last()
                .and_then(|ids| ids.as_primitive_opt::<UInt32Type>())
            else {
                return internal_err!("{NAME}: routed rows without their row numbers");
            };
            let mut at = 0;
            while at < ids.len() {
                let chunk = ids.slice(at, chunk_rows.min(ids.len() - at));
                at += chunk.len();
                let timer = self.timer.timer();
                let batch = owned(batch, &chunk)?;
                timer.done();
                let bytes = batch.get_array_memory_size();
                parts.push(Part {
                    output,
                    batch,
                    bytes,
                });
            }
        }
        Ok(parts)
    }
}

/// `batch`'s rows at `ids`, each column in buffers of its own: `take` copies a column's rows, and
/// a view array's bytes and a dictionary's used values, which `take` leaves shared with `batch`,
/// are copied too. The batch then pins no buffer of `batch`.
fn owned(batch: &RecordBatch, ids: &UInt32Array) -> Result<RecordBatch> {
    let columns = take_arrays(batch.columns(), ids, None)?
        .into_iter()
        .map(own_bytes)
        .collect::<Result<Vec<_>>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(ids.len()));
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &options,
    )?)
}

fn own_bytes(array: ArrayRef) -> Result<ArrayRef> {
    if let Some(strings) = array.as_string_view_opt() {
        return Ok(Arc::new(strings.gc()));
    }
    if let Some(bytes) = array.as_binary_view_opt() {
        return Ok(Arc::new(bytes.gc()));
    }
    if let Some(dictionary) = array.as_any_dictionary_opt() {
        return Ok(garbage_collect_any_dictionary(dictionary)?);
    }
    Ok(array)
}

/// An input task's handle on one output: its queue until the output's stream is dropped, and
/// its spill channel.
struct Output {
    queue: Option<UnboundedSender<Item>>,
    spill: SpillPoolSink,
}

impl Output {
    fn is_open(&self) -> bool {
        self.queue.is_some()
    }

    fn send(&mut self, item: Item) {
        let closed = match &self.queue {
            Some(queue) => queue.send(item).is_err(),
            None => false,
        };
        if closed {
            self.queue = None;
        }
    }

    fn spill(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.is_open() {
            self.spill.push_batch(batch)?;
            self.send(Item::Spilled);
        }
        Ok(())
    }
}

/// RepartitionExec's per-input metrics, under its names.
struct InputMetrics {
    fetch_time: Time,
    repartition_time: Time,
    send_time: Time,
}

impl InputMetrics {
    fn new(input: usize, metrics: &ExecutionPlanMetricsSet) -> Self {
        Self {
            fetch_time: MetricBuilder::new(metrics).subset_time("fetch_time", input),
            repartition_time: MetricBuilder::new(metrics).subset_time("repartition_time", input),
            send_time: MetricBuilder::new(metrics).subset_time("send_time", input),
        }
    }
}

/// Routes `input`'s batches to `outputs` until it ends or every output's stream is dropped.
async fn pull(
    mut input: SendableRecordBatchStream,
    mut splitter: Splitter,
    mut outputs: Outputs,
    metrics: InputMetrics,
) -> Result<()> {
    // However the task ends, a task waiting on the bound may take the room it leaves.
    let _turn = outputs.bound.clone().map(Turn);
    let mut until_yield = outputs.outputs.len();
    while outputs.outputs.iter().any(Output::is_open) {
        let timer = metrics.fetch_time.timer();
        let next = input.next().await;
        timer.done();
        let Some(batch) = next.transpose()? else {
            break;
        };
        if batch.num_rows() == 0 {
            continue;
        }
        let parts = splitter.split(&batch)?;
        // As RepartitionExec's, the time to send includes waiting for the consumers.
        let timer = metrics.send_time.timer();
        outputs.send(parts)?;
        if let Some(bound) = &outputs.bound {
            bound.after_queueing().await;
        }
        timer.done();
        // As RepartitionExec does: an input that is always ready would never let others run.
        if until_yield == 0 {
            tokio::task::yield_now().await;
            until_yield = outputs.outputs.len();
        } else {
            until_yield -= 1;
        }
    }
    Ok(())
}

/// An input task's handles on every output, the reservation its queued batches are split from,
/// and the head's bound if it has one.
struct Outputs {
    outputs: Vec<Output>,
    reservation: MemoryReservation,
    bound: Option<Arc<Bound>>,
}

impl Outputs {
    /// Queues an input batch's `parts` in memory under one reservation, or spills every one of
    /// them when the pool refuses it.
    fn send(&mut self, parts: Vec<Part>) -> Result<()> {
        let bytes = parts.iter().map(|part| part.bytes).sum();
        let in_memory = self.reservation.try_grow(bytes).is_ok();
        let count = self.outputs.len();
        for part in parts {
            let Some(output) = self.outputs.get_mut(part.output) else {
                return internal_err!("{NAME} routed rows to output {} of {count}", part.output);
            };
            if in_memory {
                let reservation = self.reservation.split(part.bytes);
                let queued = self
                    .bound
                    .as_ref()
                    .and_then(|bound| bound.queue(part.output, part.bytes));
                output.send(Item::Memory(part.batch, reservation, queued));
            } else {
                output.spill(&part.batch)?;
            }
        }
        Ok(())
    }
}

/// Waits for an input task and, if it failed or panicked, fails every output with its error, so
/// no output ends as if it had all its rows.
async fn finish(task: SpawnedTask<Result<()>>, queues: Vec<UnboundedSender<Item>>) {
    let error = match task.join().await {
        Ok(Ok(())) => return,
        Ok(Err(error)) => error,
        Err(error) => exec_datafusion_err!("{NAME} input task failed: {error}"),
    };
    let error = Arc::new(error);
    for queue in queues {
        let _ = queue.send(Item::Failed(Arc::clone(&error)));
    }
}

/// One output: its queue's batches, a spilled one read back from its spill channel in its turn.
struct OutputStream {
    schema: SchemaRef,
    queue: Queue,
    reading_spill: bool,
    metrics: BaselineMetrics,
    _tasks: Arc<Vec<SpawnedTask<()>>>,
}

impl OutputStream {
    fn poll_queue(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<RecordBatch>>> {
        loop {
            if self.reading_spill {
                let batch = ready!(self.queue.spilled.poll_next_unpin(cx));
                self.reading_spill = false;
                return Poll::Ready(Some(batch.unwrap_or_else(|| {
                    internal_err!("{NAME}: a spilled batch is missing from its spill channel")
                })));
            }
            match ready!(self.queue.receiver.poll_recv(cx)) {
                // Its part of the reservation is freed, and its bytes leave the bound, as it leaves.
                Some(Item::Memory(batch, _reservation, _queued)) => {
                    return Poll::Ready(Some(Ok(batch)));
                }
                Some(Item::Spilled) => self.reading_spill = true,
                Some(Item::Failed(error)) => {
                    return Poll::Ready(Some(Err(DataFusionError::from(&error))));
                }
                None => return Poll::Ready(None),
            }
        }
    }
}

impl Stream for OutputStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = self.poll_queue(cx);
        self.metrics.record_poll(poll)
    }
}

impl RecordBatchStream for OutputStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl Debug for ShuffleHeadExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(NAME)
            .field("partitioning", &self.partitioning)
            .finish()
    }
}

impl DisplayAs for ShuffleHeadExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        write!(
            f,
            "{NAME}: partitioning={}, input_partitions={}",
            self.partitioning,
            self.input.output_partitioning().partition_count()
        )
    }
}

impl ExecutionPlan for ShuffleHeadExec {
    fn name(&self) -> &str {
        NAME
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for expr in routing_exprs(&self.partitioning).unwrap_or_default() {
            if matches!(f(&expr)?, TreeNodeRecursion::Stop) {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let input = require_one_child(children)?;
        let repartition = RepartitionExec::try_new(input, self.partitioning.clone())?;
        Ok(Arc::new(Self::new(&repartition, self.bounded)))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal_datafusion_err!("{NAME}: its state's lock is poisoned"))?;
        if matches!(*state, HeadState::Idle) {
            *state = match self.start(&context) {
                Ok(started) => HeadState::Started(started),
                Err(error) => HeadState::Failed(Arc::new(error)),
            };
        }
        let started = match &mut *state {
            HeadState::Started(started) => started,
            HeadState::Failed(error) => return Err(DataFusionError::from(&*error)),
            HeadState::Idle => return internal_err!("{NAME} did not start"),
        };
        let Some(queue) = started.queues.get_mut(partition).and_then(Option::take) else {
            return internal_err!("{NAME}: output {partition} executed twice or out of range");
        };
        if let Some(bound) = &started.bound {
            bound.mark_read(partition);
        }
        Ok(Box::pin(OutputStream {
            schema: self.schema(),
            queue,
            reading_spill: false,
            metrics: BaselineMetrics::new(&self.metrics, partition),
            _tasks: Arc::clone(&started.tasks),
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[cfg(test)]
mod tests;
