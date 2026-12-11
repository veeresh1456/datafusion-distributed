use crate::common::TreeNodeExt;
use crate::stage::LocalStage;
use crate::{NetworkBoundary, NetworkBoundaryExt, NetworkCoalesceExec, Stage};
use datafusion::common::Result;
use datafusion::common::tree_node::Transformed;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, ReplaceChildrenOptions,
};
use std::sync::Arc;
use uuid::Uuid;

/// Prepares every [NetworkBoundary] in the plan for distributed execution:
/// - Elides ones whose producer and consumer sides both run on a single task
/// - Scales the producer-stage head of the survivors to feed all consumer tasks
/// - Stamps each surviving stage with a unique `(query_id, num)` identifier.
/// - Makes each producer task under a [SortPreservingMergeExec] merge its own partitions.
pub(crate) fn prepare_network_boundaries(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut stage_id = 1;
    let query_id = Uuid::new_v4();

    let transformed = plan.transform_up_with_task_count(1, |plan, task_count| {
        let Some(nb) = plan.as_network_boundary() else {
            return merge_in_each_task(plan, task_count);
        };
        // If the input stage is already remote, it was already sent over the network, so nothing else
        // we can do here.
        let Stage::Local(input_stage) = nb.input_stage() else {
            return Ok(Transformed::no(plan));
        };

        // 1) If there are both 1 producer and consumer tasks, optimize the network boundary out.
        if task_count == 1 && input_stage.tasks == 1 {
            return Ok(Transformed::yes(Arc::clone(&input_stage.plan)));
        }

        // 2) Scale up the head node of the input stage in order to account for the amount of partition
        //    and consumer count above it.
        let plan = nb
            .producer_head(task_count)?
            .insert(Arc::clone(&input_stage.plan))?;

        // 3) Make sure the input stage can be uniquely identified with a stage index and query id.
        //    If there were already some `query_id` and `num` that's fine.
        let nb = nb.with_input_stage(Stage::Local(LocalStage {
            query_id,
            num: stage_id,
            plan,
            tasks: input_stage.tasks,
            metrics_set: Default::default(),
        }))?;
        stage_id += 1;
        Ok(Transformed::yes(nb))
    })?;

    Ok(transformed.data)
}

/// A [SortPreservingMergeExec] over a surviving [NetworkCoalesceExec] whose producer tasks have
/// more than one partition each, with each task merging its own partitions first.
///
/// A consumer reads all the partitions of one producer task over one connection, under one buffer
/// budget, and the merge waits for every input's first batch. A partition that sends more than the
/// budget before a sibling's first batch arrives stops the connection with that batch still behind
/// it, and the query waits forever (datafusion-distributed #984). With one sorted stream per task,
/// each connection carries a single input of the merge. Peer: Trino's distributed sort, a
/// `LocalMergeSourceOperator` in each task and a `MergeOperator` over one stream per task.
fn merge_in_each_task(
    plan: Arc<dyn ExecutionPlan>,
    consumer_tasks: usize,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(merge) = plan.downcast_ref::<SortPreservingMergeExec>() else {
        return Ok(Transformed::no(plan));
    };
    let Some(coalesce) = merge.input().downcast_ref::<NetworkCoalesceExec>() else {
        return Ok(Transformed::no(plan));
    };
    let Stage::Local(stage) = coalesce.input_stage() else {
        return Ok(Transformed::no(plan));
    };
    if stage.plan.output_partitioning().partition_count() <= 1 {
        return Ok(Transformed::no(plan));
    }
    let task_merge: Arc<dyn ExecutionPlan> = Arc::new(
        SortPreservingMergeExec::new(merge.expr().clone(), Arc::clone(&stage.plan))
            .with_fetch(merge.fetch()),
    );
    let input = NetworkCoalesceExec::try_from_stage(
        Stage::Local(LocalStage {
            plan: Arc::clone(&task_merge),
            ..stage.clone()
        }),
        Arc::clone(task_merge.properties()),
        consumer_tasks,
    )?;
    let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
    Ok(Transformed::yes(plan.replace_children(vec![Arc::new(input)], options)?))
}

#[cfg(test)]
mod tests {
    use crate::test_utils::in_memory_channel_resolver::{
        InMemoryChannelResolver, InMemoryWorkerResolver,
    };
    use crate::{
        DistributedExt, NetworkCoalesceExec, SessionStateBuilderExt, WorkerQueryContext,
        create_distributed_plan,
    };
    use datafusion::arrow::array::{AsArray, Int64Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::common::{Result, internal_err};
    use datafusion::execution::{
        SendableRecordBatchStream, SessionState, SessionStateBuilder, TaskContext,
    };
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::{
        EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
    };
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, collect,
    };
    use datafusion::prelude::SessionContext;
    use datafusion_proto::physical_plan::{
        PhysicalExtensionCodec, PhysicalProtoConverterExtension,
    };
    use futures::stream;
    use std::fmt::Formatter;
    use std::sync::Arc;
    use std::time::Duration;

    /// Rows of each batch [LateSiblingExec] sends.
    const ROWS: i64 = 8192;

    /// A sorted merge over 2 producer tasks of 2 partitions each, with a budget of one byte a
    /// connection. In each task partition 0 sends 3 batches at once, and partition 1 its batch only
    /// once the runtime has nothing else to run, as a sort that finishes late does. The clock is
    /// paused, so it moves only then. Read over the task's one connection, partition 1's batch is
    /// then behind partition 0's second batch, which the merge doesn't take; the clock's next move
    /// is the bound below, which a merge that waits forever fails.
    #[tokio::test(start_paused = true)]
    async fn merge_reads_a_late_sorted_partition_behind_its_sibling() -> Result<()> {
        let ctx = cluster()?;
        let leaf: Arc<dyn ExecutionPlan> = Arc::new(LateSiblingExec::new());
        let coalesce = Arc::new(NetworkCoalesceExec::try_new(leaf, 2, 1)?);
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(SortPreservingMergeExec::new(by_v(), coalesce));
        let plan = create_distributed_plan(plan, &ctx.state()).await?;

        let query = collect(plan, ctx.task_ctx());
        let batches = tokio::time::timeout(Duration::from_secs(3600), query)
            .await
            .expect("the merge waited for a batch its connection never delivered")?;

        let values: Vec<i64> = batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
            .collect();
        // Each task: the even numbers below 6 * ROWS, then the odd ones below 2 * ROWS.
        let mut rows: Vec<i64> = (0..3 * ROWS).map(|i| 2 * i).collect();
        rows.extend((0..ROWS).map(|i| 2 * i + 1));
        let mut expected = [rows.clone(), rows].concat();
        expected.sort_unstable();
        assert_eq!(values, expected);
        Ok(())
    }

    fn cluster() -> Result<SessionContext> {
        async fn worker(ctx: WorkerQueryContext) -> Result<SessionState> {
            Ok(ctx
                .builder
                .with_distributed_user_codec(LateSiblingCodec)
                .build())
        }
        let channels = InMemoryChannelResolver::from_session_builder(worker);
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_distributed_planner()
            .with_distributed_worker_resolver(InMemoryWorkerResolver::new(2))
            .with_distributed_channel_resolver(channels)
            .with_distributed_user_codec(LateSiblingCodec)
            // Shared by the 2 producer tasks' connections: one byte each, less than any message.
            .with_distributed_worker_connection_buffer_budget_bytes(2)?
            .build();
        Ok(SessionContext::from(state))
    }

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]))
    }

    fn by_v() -> LexOrdering {
        LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("v", 0)))])
            .expect("one sort expression")
    }

    /// A batch of `2 * i + odd` for `i` in `from..from + ROWS`.
    fn batch(from: i64, odd: i64) -> Result<RecordBatch> {
        let values: Int64Array = (from..from + ROWS).map(|i| 2 * i + odd).collect();
        Ok(RecordBatch::try_new(schema(), vec![Arc::new(values)])?)
    }

    /// Two partitions sorted by `v`: partition 0 has 3 batches ready, partition 1 one batch that
    /// comes when the clock moves.
    #[derive(Debug)]
    struct LateSiblingExec {
        properties: Arc<PlanProperties>,
    }

    impl LateSiblingExec {
        fn new() -> Self {
            Self {
                properties: Arc::new(PlanProperties::new(
                    EquivalenceProperties::new_with_orderings(schema(), [by_v()]),
                    Partitioning::UnknownPartitioning(2),
                    EmissionType::Incremental,
                    Boundedness::Bounded,
                )),
            }
        }
    }

    impl DisplayAs for LateSiblingExec {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            write!(f, "LateSiblingExec")
        }
    }

    impl ExecutionPlan for LateSiblingExec {
        fn name(&self) -> &str {
            "LateSiblingExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(
            &self,
            partition: usize,
            _: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            if partition == 0 {
                let ready = stream::iter([batch(0, 0), batch(ROWS, 0), batch(2 * ROWS, 0)]);
                return Ok(Box::pin(RecordBatchStreamAdapter::new(schema(), ready)));
            }
            let late = stream::once(async {
                tokio::time::sleep(Duration::from_secs(1)).await;
                batch(0, 1)
            });
            Ok(Box::pin(RecordBatchStreamAdapter::new(schema(), late)))
        }
    }

    #[derive(Debug)]
    struct LateSiblingCodec;

    impl PhysicalExtensionCodec for LateSiblingCodec {
        fn try_decode(
            &self,
            _buf: &[u8],
            inputs: &[Arc<dyn ExecutionPlan>],
            _ctx: &TaskContext,
            _proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            if !inputs.is_empty() {
                return internal_err!("LateSiblingExec has no children");
            }
            Ok(Arc::new(LateSiblingExec::new()))
        }

        fn try_encode(
            &self,
            node: Arc<dyn ExecutionPlan>,
            _buf: &mut Vec<u8>,
            _proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> Result<()> {
            if !node.is::<LateSiblingExec>() {
                return internal_err!("expected LateSiblingExec, got {}", node.name());
            }
            Ok(())
        }
    }
}
