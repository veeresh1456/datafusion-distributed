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
//! its rows' bytes.
//!
//! Memory: each input task reserves the bytes of all its outputs' batches for an input batch at
//! once, a single call to the pool per input batch however many outputs there are; each batch
//! carries its part of that reservation and frees it when its output stream hands it on. On a
//! refusal the input batch's outputs are spilled through DataFusion's spill pool, one spill
//! channel per output, as [RepartitionExec] spills, and read back in their turn.
//!
//! Flow: the per-output queues are unbounded, with spill on refusal, and nothing here waits.
//! [RepartitionExec] also stops an input while every output holds a batch (its gate, private to
//! DataFusion); with as many outputs as a shuffle has one is nearly always empty, so its queues
//! behave the same, but with few outputs this head keeps pulling where [RepartitionExec] would
//! hold. Order-preserving and round-robin heads keep [RepartitionExec] (see [producer_head]).
//!
//! Peers: Trino's `PagePartitioner`, which appends each row to its destination's own page
//! builder, and Velox's `PartitionedOutput`, which copies each destination's rows into a vector
//! of its own.

use crate::common::require_one_child;
use crate::execution_plans::uncoalesced;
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
/// [ShuffleHeadExec]; any other [RepartitionExec] runs without DataFusion's coalescer
/// ([uncoalesced]); any other head as it is.
pub(crate) fn producer_head(head: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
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
    Ok(Arc::new(ShuffleHeadExec::new(repartition)))
}

pub(crate) struct ShuffleHeadExec {
    input: Arc<dyn ExecutionPlan>,
    partitioning: Partitioning,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    state: Mutex<HeadState>,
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
}

/// One output's batches: in memory or a marker for the next batch of its spill channel.
struct Queue {
    receiver: UnboundedReceiver<Item>,
    spilled: SendableRecordBatchStream,
}

enum Item {
    /// A batch and its part of its input task's reservation, freed when it leaves.
    Memory(RecordBatch, MemoryReservation),
    Spilled,
    Failed(Arc<DataFusionError>),
}

impl ShuffleHeadExec {
    fn new(repartition: &RepartitionExec) -> Self {
        Self {
            input: Arc::clone(repartition.input()),
            partitioning: repartition.partitioning().clone(),
            properties: Arc::clone(repartition.properties()),
            metrics: ExecutionPlanMetricsSet::new(),
            state: Mutex::new(HeadState::Idle),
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
        let mut tasks = Vec::with_capacity(inputs);
        for input in 0..inputs {
            let metrics = InputMetrics::new(input, &self.metrics);
            let timer = metrics.fetch_time.timer();
            let stream = self.input.execute(input, Arc::clone(context))?;
            timer.done();
            let splitter = routing.splitter(metrics.repartition_time.clone())?;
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
            let task = SpawnedTask::spawn(pull(stream, splitter, outputs, reservation, metrics));
            tasks.push(SpawnedTask::spawn(finish(task, senders.clone())));
        }
        // The queues end once every input task, and the task waiting on it, has dropped its
        // senders, and each spill channel once every input task has dropped its writer.
        Ok(Started {
            queues,
            tasks: Arc::new(tasks),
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

    /// One input task's router. A range partitioner takes its keys' types from the schema
    /// (`try_new_range_partitioner`); `BatchPartitioner::try_new` would take them from the
    /// split points and panic on ones it can't type.
    fn splitter(&self, timer: Time) -> Result<Splitter> {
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
        })
    }
}

struct Splitter {
    routing: Routing,
    partitioner: BatchPartitioner,
    timer: Time,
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
            let timer = self.timer.timer();
            let batch = owned(batch, ids)?;
            timer.done();
            let bytes = batch.get_array_memory_size();
            parts.push(Part {
                output,
                batch,
                bytes,
            });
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
    mut outputs: Vec<Output>,
    reservation: MemoryReservation,
    metrics: InputMetrics,
) -> Result<()> {
    let mut until_yield = outputs.len();
    while outputs.iter().any(Output::is_open) {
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
        let timer = metrics.send_time.timer();
        send(parts, &mut outputs, &reservation)?;
        timer.done();
        // As RepartitionExec does: an input that is always ready would never let others run.
        if until_yield == 0 {
            tokio::task::yield_now().await;
            until_yield = outputs.len();
        } else {
            until_yield -= 1;
        }
    }
    Ok(())
}

/// Queues an input batch's `parts` in memory under one reservation, or spills every one of them
/// when the pool refuses it.
fn send(parts: Vec<Part>, outputs: &mut [Output], reservation: &MemoryReservation) -> Result<()> {
    let bytes = parts.iter().map(|part| part.bytes).sum();
    let in_memory = reservation.try_grow(bytes).is_ok();
    for part in parts {
        let count = outputs.len();
        let Some(output) = outputs.get_mut(part.output) else {
            return internal_err!("{NAME} routed rows to output {} of {count}", part.output);
        };
        if in_memory {
            output.send(Item::Memory(part.batch, reservation.split(part.bytes)));
        } else {
            output.spill(&part.batch)?;
        }
    }
    Ok(())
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
                // Its part of the reservation is freed as it leaves.
                Some(Item::Memory(batch, _reservation)) => return Poll::Ready(Some(Ok(batch))),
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
        Ok(Arc::new(Self::new(&repartition)))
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
mod tests {
    use super::*;
    use datafusion::arrow::array::{Int64Array, StringArray, StringViewArray};
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::common::ScalarValue;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr, RangePartitioning, SplitPoint};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
    use datafusion::prelude::{SessionConfig, SessionContext};

    /// `count` rows from `first` on: an id; a hash, the id mod 100; a key, null on every fifth
    /// row; a number, null on every third; and a `width`-byte string, as a view.
    fn rows(first: i64, count: usize, width: usize) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("h", DataType::UInt32, false),
            Field::new("k", DataType::Utf8, true),
            Field::new("d", DataType::Int64, true),
            Field::new("s", DataType::Utf8View, false),
        ]));
        let ids: Vec<i64> = (first..first + count as i64).collect();
        let hashes = UInt32Array::from_iter_values(ids.iter().map(|id| (id % 100) as u32));
        let keys = StringArray::from_iter(
            ids.iter()
                .map(|id| (id % 5 != 0).then(|| format!("k{}", id % 7))),
        );
        let numbers = Int64Array::from_iter(ids.iter().map(|id| (id % 3 != 0).then_some(id % 11)));
        let strings =
            StringViewArray::from_iter_values(ids.iter().map(|id| format!("{id:0width$}")));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(hashes),
            Arc::new(keys),
            Arc::new(numbers),
            Arc::new(strings),
        ];
        RecordBatch::try_new(schema, columns).unwrap()
    }

    /// Ids 0 to 199 in two input partitions.
    fn input(width: usize) -> (Arc<dyn ExecutionPlan>, SchemaRef) {
        let (first, second) = (rows(0, 100, width), rows(100, 100, width));
        let schema = first.schema();
        let input: Arc<dyn ExecutionPlan> = MemorySourceConfig::try_new_exec(
            &[vec![first], vec![second]],
            Arc::clone(&schema),
            None,
        )
        .unwrap();
        (input, schema)
    }

    /// The head that runs in place of `repartition`; the tests fail if it is not this head.
    fn head(input: Arc<dyn ExecutionPlan>, partitioning: Partitioning) -> Arc<dyn ExecutionPlan> {
        let repartition = RepartitionExec::try_new(input, partitioning).unwrap();
        let head = producer_head(Arc::new(repartition)).unwrap();
        assert_eq!(head.name(), NAME);
        head
    }

    /// Each output partition's ids, sorted, reading the partitions one after another.
    async fn ids_by_partition(
        plan: &Arc<dyn ExecutionPlan>,
        ctx: &Arc<TaskContext>,
    ) -> Vec<Vec<i64>> {
        let mut partitions = Vec::new();
        for partition in 0..plan.output_partitioning().partition_count() {
            let mut stream = plan.execute(partition, Arc::clone(ctx)).unwrap();
            let mut ids = Vec::new();
            while let Some(batch) = stream.next().await {
                let batch = batch.unwrap();
                ids.extend(
                    batch
                        .column(0)
                        .as_primitive::<Int64Type>()
                        .values()
                        .iter()
                        .copied(),
                );
            }
            ids.sort_unstable();
            partitions.push(ids);
        }
        partitions
    }

    /// Consumers rely on every row reaching the partition DataFusion's own repartition sends it
    /// to: a keyed write's sort and writer own the rows of their range or hash.
    async fn assert_routed_as_repartition_exec(partitioning: Partitioning) {
        let (input, _) = input(20);
        let ctx = SessionContext::new().task_ctx();
        let repartition: Arc<dyn ExecutionPlan> =
            Arc::new(RepartitionExec::try_new(Arc::clone(&input), partitioning.clone()).unwrap());
        let want = ids_by_partition(&repartition, &ctx).await;
        let got = ids_by_partition(&head(input, partitioning), &ctx).await;
        assert_eq!(got, want);
        assert_eq!(got.iter().map(Vec::len).sum::<usize>(), 200);
    }

    #[tokio::test]
    async fn a_hash_shuffle_routes_each_row_as_repartition_exec_does() {
        let (_, schema) = input(20);
        let keys = vec![col("k", &schema).unwrap(), col("d", &schema).unwrap()];
        assert_routed_as_repartition_exec(Partitioning::Hash(keys, 7)).await;
    }

    /// A keyed write cuts its ranges at (hash, NULL, NULL), before every row of the hash; rows
    /// at a cut's hash with null keys equal the cut (ids 50 and 150 have hash 50; 150 has both
    /// keys null).
    #[tokio::test]
    async fn a_range_shuffle_cut_at_hash_null_null_routes_each_row_as_repartition_exec_does() {
        let (_, schema) = input(20);
        let ordering = LexOrdering::new(
            ["h", "k", "d"].map(|name| PhysicalSortExpr::new_default(col(name, &schema).unwrap())),
        )
        .unwrap();
        let cut = |hash: u32| {
            SplitPoint::new(vec![
                ScalarValue::UInt32(Some(hash)),
                ScalarValue::Utf8(None),
                ScalarValue::Int64(None),
            ])
        };
        let range = RangePartitioning::try_new(ordering, vec![cut(25), cut(50), cut(75)]).unwrap();
        assert_routed_as_repartition_exec(Partitioning::Range(range)).await;
    }

    /// Under a pool that refuses every input batch's outputs (about 1 MiB each), and one that
    /// holds one of the two, every row still arrives once, the spilled ones read back from disk,
    /// and reading the outputs one after another does not hang.
    #[tokio::test]
    async fn under_a_tight_pool_every_row_arrives_once() {
        for limit in [1, 1536 * 1024] {
            let (input, schema) = input(10 * 1024);
            let hash = Partitioning::Hash(vec![col("id", &schema).unwrap()], 5);
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(limit, 1.0)
                .build_arc()
                .unwrap();
            let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), runtime).task_ctx();
            let mut ids = ids_by_partition(&head(input, hash), &ctx).await.concat();
            ids.sort_unstable();
            assert_eq!(ids, (0..200).collect::<Vec<i64>>(), "limit {limit}");
        }
    }

    /// A consumer holds, and reserves, what it receives: each output batch holds about its own
    /// rows' bytes, not the input batch it was cut from (a slice of 6 of 100 rows of 10 KiB would
    /// hold the whole 1 MiB).
    #[tokio::test]
    async fn each_output_batch_holds_only_its_own_rows() {
        let parent = rows(0, 100, 10 * 1024);
        let per_row = parent.get_array_memory_size() / parent.num_rows();
        let (input, schema) = input(10 * 1024);
        let hash = Partitioning::Hash(vec![col("id", &schema).unwrap()], 16);
        let head = head(input, hash);
        let ctx = SessionContext::new().task_ctx();
        let mut rows_seen = 0;
        for partition in 0..16 {
            let mut stream = head.execute(partition, Arc::clone(&ctx)).unwrap();
            while let Some(batch) = stream.next().await {
                let batch = batch.unwrap();
                let held = batch.get_array_memory_size();
                let own = 2 * per_row * batch.num_rows() + 4096;
                assert!(held <= own, "{held} bytes for {} rows", batch.num_rows());
                rows_seen += batch.num_rows();
            }
        }
        assert_eq!(rows_seen, 200);
    }

    /// An input that yields one batch, then fails.
    #[derive(Debug)]
    struct Failing(SchemaRef);

    impl PartitionStream for Failing {
        fn schema(&self) -> &SchemaRef {
            &self.0
        }

        fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
            let items = vec![Ok(rows(0, 10, 8)), internal_err!("the input failed")];
            let stream = futures::stream::iter(items);
            Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&self.0), stream))
        }
    }

    /// A consumer must see the producer's failure, not a short stream it would take for all rows.
    #[tokio::test]
    async fn an_input_error_reaches_every_output() {
        let schema = rows(0, 1, 8).schema();
        let failing: Arc<dyn PartitionStream> = Arc::new(Failing(Arc::clone(&schema)));
        let input = StreamingTableExec::try_new(
            Arc::clone(&schema),
            vec![failing],
            None,
            vec![],
            false,
            None,
        )
        .unwrap();
        let hash = Partitioning::Hash(vec![col("id", &schema).unwrap()], 4);
        let head = head(Arc::new(input), hash);
        let ctx = SessionContext::new().task_ctx();
        for partition in 0..4 {
            let mut stream = head.execute(partition, Arc::clone(&ctx)).unwrap();
            let mut failed = false;
            while let Some(batch) = stream.next().await {
                failed |= batch.is_err();
            }
            assert!(failed, "output {partition} ended without the input's error");
        }
    }
}
