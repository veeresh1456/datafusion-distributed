use super::*;
use crate::execution_plans::shuffle_batches::tests::nested;
use datafusion::arrow::array::{Int64Array, StringArray, StringViewArray};
use datafusion::arrow::datatypes::Int64Type;
use datafusion::common::ScalarValue;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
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
    let strings = StringViewArray::from_iter_values(ids.iter().map(|id| format!("{id:0width$}")));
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
    let input: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![first], vec![second]], Arc::clone(&schema), None)
            .unwrap();
    (input, schema)
}

/// The head that runs in place of `repartition`; the tests fail if it is not this head.
fn head(input: Arc<dyn ExecutionPlan>, partitioning: Partitioning) -> Arc<dyn ExecutionPlan> {
    head_of(input, partitioning, false)
}

fn head_of(
    input: Arc<dyn ExecutionPlan>,
    partitioning: Partitioning,
    bounded: bool,
) -> Arc<dyn ExecutionPlan> {
    let repartition = RepartitionExec::try_new(input, partitioning).unwrap();
    let head = producer_head(Arc::new(repartition), bounded).unwrap();
    assert_eq!(head.name(), NAME);
    head
}

fn ids(batch: &RecordBatch) -> impl Iterator<Item = i64> + '_ {
    batch
        .column(0)
        .as_primitive::<Int64Type>()
        .values()
        .iter()
        .copied()
}

/// Each output partition's ids, sorted, reading the partitions one after another.
async fn ids_by_partition(plan: &Arc<dyn ExecutionPlan>, ctx: &Arc<TaskContext>) -> Vec<Vec<i64>> {
    let mut partitions = Vec::new();
    for partition in 0..plan.output_partitioning().partition_count() {
        let mut stream = plan.execute(partition, Arc::clone(ctx)).unwrap();
        let mut ids = Vec::new();
        while let Some(batch) = stream.next().await {
            ids.extend(self::ids(&batch.unwrap()));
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

/// The same for views inside a struct (a jsonb value) and a list, which `take` leaves pointing at
/// the whole input batch: over a cluster's outputs each would send every document of the batch.
/// Every value, null and empty list arrives as it was.
#[tokio::test]
async fn each_output_batch_of_nested_views_holds_only_its_own_rows() {
    let parent = nested(0, 96, 10 * 1024);
    let parent_bytes = parent.get_array_memory_size();
    let schema = parent.schema();
    let input =
        MemorySourceConfig::try_new_exec(&[vec![parent.clone()]], Arc::clone(&schema), None)
            .unwrap();
    let hash = Partitioning::Hash(vec![col("id", &schema).unwrap()], 16);
    let head = head(input, hash);
    let ctx = SessionContext::new().task_ctx();
    let mut rows_seen = 0;
    for partition in 0..16 {
        let mut stream = head.execute(partition, Arc::clone(&ctx)).unwrap();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            let held = batch.get_array_memory_size();
            assert!(held < parent_bytes / 4, "{held} of {parent_bytes}");
            for (row, id) in ids(&batch).enumerate() {
                assert_eq!(batch.slice(row, 1), parent.slice(id as usize, 1));
            }
            rows_seen += batch.num_rows();
        }
    }
    assert_eq!(rows_seen, 96);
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

/// Each output's rows of a wide input batch go in chunks of at most a message (1 MiB here), so
/// the stream sending them never holds a whole input batch's part (a 58 MB part parked per
/// producer stream at 57 KB rows, wynd-db review-l); every row must still reach the partition
/// DataFusion's repartition sends it to, once.
#[tokio::test]
async fn an_outputs_rows_go_in_chunks_of_at_most_a_message_and_each_row_once() {
    // 100 rows of 60 KiB an input batch: about 3 MiB of each for each of two outputs (a format width is at most
    // 65,535).
    let width = 60 * 1024;
    let parent = rows(0, 100, width);
    let per_row = parent.get_array_memory_size() / parent.num_rows();
    let (input, schema) = input(width);
    let hash = Partitioning::Hash(vec![col("id", &schema).unwrap()], 2);
    let ctx = SessionContext::new().task_ctx();
    let repartition: Arc<dyn ExecutionPlan> =
        Arc::new(RepartitionExec::try_new(Arc::clone(&input), hash.clone()).unwrap());
    let want = ids_by_partition(&repartition, &ctx).await;
    let head = head(input, hash);
    let mut got = Vec::new();
    for partition in 0..2 {
        let mut stream = head.execute(partition, Arc::clone(&ctx)).unwrap();
        let mut partition_ids = Vec::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            let held = batch_bytes(&batch);
            assert!(held <= (1 << 20) + per_row, "{held} bytes in one chunk");
            partition_ids.extend(ids(&batch));
        }
        partition_ids.sort_unstable();
        got.push(partition_ids);
    }
    assert_eq!(got, want);
    assert_eq!(got.iter().map(Vec::len).sum::<usize>(), 200);
}

/// A bounded head's bound under [bounded_ctx]: its pool's limit over its target partitions.
const BOUND: usize = 64 * 1024;

/// Rows per batch of a [Paced] input, 1 KiB each.
const PACED_ROWS: usize = 16;

fn bounded_ctx() -> Arc<TaskContext> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_limit(8 * BOUND, 1.0)
        .build_arc()
        .unwrap();
    let config = SessionConfig::new().with_target_partitions(8);
    SessionContext::new_with_config_rt(config, runtime).task_ctx()
}

/// One input partition of `batches` batches of [PACED_ROWS] 1 KiB rows, ids from 0. At each pull
/// it fails if its task's pool holds more than [BOUND] (`checked`: a bounded producer pulls only
/// with room), tells `near` once the pool holds more than half of it, and tells `dropped`, by
/// dropping it, when its stream is dropped.
#[derive(Debug)]
struct Paced {
    schema: SchemaRef,
    batches: usize,
    checked: bool,
    near: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    dropped: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

impl PartitionStream for Paced {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let pool = Arc::clone(ctx.memory_pool());
        let mut near = self.near.lock().unwrap().take();
        let dropped = self.dropped.lock().unwrap().take();
        let (batches, checked) = (self.batches, self.checked);
        let mut next = 0;
        let stream = futures::stream::poll_fn(move |_| {
            let _dropped_with_the_stream = &dropped;
            let held = pool.reserved();
            if checked && held > BOUND {
                return Poll::Ready(Some(internal_err!("pulled holding {held} bytes")));
            }
            if held > BOUND / 2
                && let Some(near) = near.take()
            {
                let _ = near.send(());
            }
            if next == batches {
                return Poll::Ready(None);
            }
            let first = (next * PACED_ROWS) as i64;
            next += 1;
            Poll::Ready(Some(Ok(rows(first, PACED_ROWS, 1024))))
        });
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        ))
    }
}

/// A [Paced] input of 32 batches (about 18 times the bound) and its signals' receivers.
fn paced(
    checked: bool,
) -> (
    Arc<dyn ExecutionPlan>,
    SchemaRef,
    tokio::sync::oneshot::Receiver<()>,
    tokio::sync::oneshot::Receiver<()>,
) {
    let schema = rows(0, 1, 8).schema();
    let (near, near_rx) = tokio::sync::oneshot::channel();
    let (dropped, dropped_rx) = tokio::sync::oneshot::channel();
    let paced: Arc<dyn PartitionStream> = Arc::new(Paced {
        schema: Arc::clone(&schema),
        batches: 32,
        checked,
        near: Mutex::new(Some(near)),
        dropped: Mutex::new(Some(dropped)),
    });
    let input =
        StreamingTableExec::try_new(Arc::clone(&schema), vec![paced], None, vec![], false, None)
            .unwrap();
    (Arc::new(input), schema, near_rx, dropped_rx)
}

/// Every id of `streams`, sorted, reading them all at once as a keyed write's sorts do.
async fn read_all(streams: Vec<SendableRecordBatchStream>) -> Vec<i64> {
    let mut all = futures::stream::select_all(streams);
    let mut got = Vec::new();
    while let Some(batch) = all.next().await {
        got.extend(ids(&batch.unwrap()));
    }
    got.sort_unstable();
    got
}

fn all_ids() -> Vec<i64> {
    (0..(32 * PACED_ROWS) as i64).collect()
}

/// A bounded producer stops pulling while the outputs its consumers read hold its bound, and
/// goes on as they take its batches: its can't-spill queues stay within one core's part of the
/// query's share (4.6-5.6 GB a node at the 1M-row upsert, wynd-db review-l), and every row
/// still arrives once. The consumers are held until the producer nears its bound.
#[tokio::test]
async fn a_bounded_producer_waits_for_its_held_consumers_and_every_row_arrives_once() {
    let (input, schema, near, _dropped) = paced(true);
    let head = head_of(
        input,
        Partitioning::Hash(vec![col("id", &schema).unwrap()], 2),
        true,
    );
    let ctx = bounded_ctx();
    let streams = (0..2)
        .map(|p| head.execute(p, Arc::clone(&ctx)).unwrap())
        .collect();
    near.await.unwrap();
    assert_eq!(read_all(streams).await, all_ids());
}

/// With no consumer reading yet, a bounded producer stops at its bound; an unbounded one reads its
/// whole input into queues that can't spill (4.6-5.6 GB a node at the 1M-row upsert, wynd-db
/// review-l). Deterministic: the input tells when it ends, the bound when a producer waits, and
/// 32 batches are far past the bound, so only one of the two can happen first.
#[tokio::test]
async fn with_no_consumer_reading_a_bounded_producer_stops_at_its_bound() {
    let (input, schema, _near, input_ended) = paced(false);
    let head = head_of(
        input,
        Partitioning::Hash(vec![col("id", &schema).unwrap()], 2),
        true,
    );
    let ctx = bounded_ctx();
    let streams: Vec<_> = (0..2)
        .map(|p| head.execute(p, Arc::clone(&ctx)).unwrap())
        .collect();
    tokio::select! {
        biased;
        _ = crate::execution_plans::shuffle_bound::WAITING.notified() => {}
        _ = input_ended => panic!("the producer read its whole input with no consumer reading"),
    }
    // The bound and the one batch past it, each counted with its arrays' overhead.
    let held = ctx.memory_pool().reserved();
    assert!(held <= 2 * BOUND, "{held} bytes queued");
    assert_eq!(read_all(streams).await, all_ids());
}

/// A statement cancelled, or past its deadline, while its producer waits on the bound drops its
/// plan and streams: the producer's input tasks must end, not wait for consumers that are gone.
#[tokio::test]
async fn a_producer_waiting_on_its_bound_ends_when_the_statement_is_cancelled() {
    let (input, schema, near, dropped) = paced(true);
    let head = head_of(
        input,
        Partitioning::Hash(vec![col("id", &schema).unwrap()], 2),
        true,
    );
    let ctx = bounded_ctx();
    let streams: Vec<_> = (0..2)
        .map(|p| head.execute(p, Arc::clone(&ctx)).unwrap())
        .collect();
    near.await.unwrap();
    drop(streams);
    drop(head);
    assert!(dropped.await.is_err(), "the input task was aborted");
}

/// A consumer refused its memory (53200) fails and drops its output while the producer waits on
/// the bound: that output's queued rows leave the bound, so the producer goes on and the other
/// consumers get every row of theirs instead of waiting forever.
#[tokio::test]
async fn a_consumer_refused_its_memory_while_the_producer_waits_leaves_the_others_every_row() {
    let (input, schema, near, _dropped) = paced(true);
    let hash = Partitioning::Hash(vec![col("id", &schema).unwrap()], 2);
    let batches: Vec<_> = (0..32)
        .map(|i| rows(i * PACED_ROWS as i64, PACED_ROWS, 1024))
        .collect();
    let all = MemorySourceConfig::try_new_exec(&[batches], Arc::clone(&schema), None).unwrap();
    let repartition: Arc<dyn ExecutionPlan> =
        Arc::new(RepartitionExec::try_new(all, hash.clone()).unwrap());
    let want = ids_by_partition(&repartition, &SessionContext::new().task_ctx()).await;
    let head = head_of(input, hash, true);
    let ctx = bounded_ctx();
    let first = head.execute(0, Arc::clone(&ctx)).unwrap();
    let mut refused = head.execute(1, Arc::clone(&ctx)).unwrap();
    near.await.unwrap();
    let batch = refused.next().await.unwrap().unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
    let consumer = MemoryConsumer::new("consumer").register(&pool);
    let error = consumer
        .try_grow(batch.get_array_memory_size())
        .unwrap_err();
    assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
    drop(refused);
    assert_eq!(read_all(vec![first]).await, want[0]);
}

/// An output whose consumer reads it only after the others end (no stream for it yet) is not
/// held to the bound: a producer waiting on it would never be woken, and the others would never
/// end.
#[tokio::test]
async fn an_output_read_only_after_the_others_end_does_not_hold_the_producer() {
    let (input, schema, _near, _dropped) = paced(false);
    let head = head_of(
        input,
        Partitioning::Hash(vec![col("id", &schema).unwrap()], 3),
        true,
    );
    let ctx = bounded_ctx();
    let first = (0..2)
        .map(|p| head.execute(p, Arc::clone(&ctx)).unwrap())
        .collect();
    let mut got = read_all(first).await;
    got.extend(read_all(vec![head.execute(2, ctx).unwrap()]).await);
    got.sort_unstable();
    assert_eq!(got, all_ids());
}
