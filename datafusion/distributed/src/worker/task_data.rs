use crate::common::OnceLockResult;
use crate::common::now_ns;
use crate::{
    MaxLatencyMetric, ProducerHead, TaskCompletedDynamicFilters, TaskMetrics, TaskOutcome,
};
use datafusion::arrow::array::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::{Metric, MetricValue, MetricsSet};
use futures::{Stream, StreamExt, TryStreamExt, future, stream};
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::oneshot;

#[derive(Clone, Debug)]
/// TaskData stores state for a single task being executed by this Endpoint. It may be shared
/// by concurrent requests for the same task which execute separate partitions.
pub struct TaskData {
    /// Task context suitable for execute different partitions from the same task.
    pub(crate) task_ctx: Arc<TaskContext>,
    pub(crate) base_plan: Arc<dyn ExecutionPlan>,
    pub(crate) final_plan: Arc<OnceLockResult<Arc<dyn ExecutionPlan>>>,
    /// Sender half of the metrics channel. `impl_coordinator_channel` takes this (via
    /// `Option::take`) when the coordinator channel reaches EOS, sending the collected metrics
    /// back to the coordinator through the `CoordinatorChannel` side channel.
    pub(super) metrics_tx: Arc<std::sync::Mutex<Option<oneshot::Sender<TaskMetrics>>>>,
    /// Sender half of the completed dynamic-filter channel. It is absent when the user does not
    /// want to display dynamic filters.
    pub(super) completed_dynamic_filters_tx:
        Arc<std::sync::Mutex<Option<oneshot::Sender<TaskCompletedDynamicFilters>>>>,
    /// Metrics related to the execution of a task within a stage. This metrics, instead of being
    /// associated to a specific node, they are global to the task, like the time at which the plan
    /// was fed by the coordinator to the worker.
    pub(super) task_data_metrics: Arc<TaskDataMetrics>,
    /// Records how the task's partition streams end, to report the task's [TaskOutcome].
    pub(super) outcome_tracker: Arc<TaskOutcomeTracker>,
}

/// Records the first error and the number of finished partition streams of a task.
#[derive(Debug, Default)]
pub(super) struct TaskOutcomeTracker {
    first_error: OnceLock<Arc<DataFusionError>>,
    finished_partitions: AtomicUsize,
    /// Partition streams that ended, failed or were dropped before their end.
    closed_partitions: AtomicUsize,
}

/// A partition stream that is still open. Dropping it counts the partition as closed.
struct OpenPartition(Arc<TaskOutcomeTracker>);

impl Drop for OpenPartition {
    fn drop(&mut self) {
        self.0.closed_partitions.fetch_add(1, Ordering::Release);
    }
}

impl TaskOutcomeTracker {
    /// Wraps a partition stream to record its errors and its end. Errors are passed on as
    /// [DataFusionError::Shared], so that the tracker can keep a reference to them.
    pub(super) fn track(
        self: &Arc<Self>,
        stream: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
    ) -> impl Stream<Item = Result<RecordBatch>> + Send + 'static {
        let on_error = Arc::clone(self);
        let on_end = Arc::clone(self);
        let end_marker = stream::once(async move {
            on_end.finished_partitions.fetch_add(1, Ordering::Release);
            None
        });
        stream
            .map_err(move |err| {
                let err = match err {
                    DataFusionError::Shared(err) => err,
                    err => Arc::new(err),
                };
                let _ = on_error.first_error.set(Arc::clone(&err));
                DataFusionError::Shared(err)
            })
            .chain(end_marker.filter_map(future::ready))
    }

    /// Wraps a partition stream to count it as closed as soon as it ends or is dropped.
    pub(super) fn track_open<T>(
        self: &Arc<Self>,
        stream: impl Stream<Item = T> + Send + 'static,
    ) -> impl Stream<Item = T> + Send + 'static
    where
        T: Send + 'static,
    {
        let open = OpenPartition(Arc::clone(self));
        let end_marker = stream::once(async move {
            drop(open);
            None
        });
        stream.chain(end_marker.filter_map(future::ready))
    }

    /// Whether all the `partition_count` partitions of a task were executed and are closed.
    fn all_closed(&self, partition_count: usize) -> bool {
        self.closed_partitions.load(Ordering::Acquire) == partition_count
    }

    /// Returns the outcome of a task whose final plan has `partition_count` partitions.
    pub(super) fn outcome(&self, partition_count: usize) -> TaskOutcome<'_> {
        if let Some(err) = self.first_error.get() {
            TaskOutcome::Failed(err)
        } else if self.finished_partitions.load(Ordering::Acquire) == partition_count {
            TaskOutcome::Succeeded
        } else {
            TaskOutcome::Incomplete
        }
    }
}

pub(crate) const PLAN_ADDED_AT_METRIC: &str = "plan_added_at";
pub(crate) const PLAN_EXECUTED_AT_METRIC: &str = "plan_executed_at";
pub(crate) const PLAN_FINISHED_AT_METRIC: &str = "plan_finished_at";

#[derive(Debug)]
pub(super) struct TaskDataMetrics {
    pub(super) query_start_time_ns: usize,
    /// When the plan was set by the coordinator.
    pub(super) plan_added_at: MaxLatencyMetric,
    /// When the plan execution was triggered by the parent worker.
    pub(super) plan_executed_at: MaxLatencyMetric,
    /// When the execution stream finished.
    pub(super) plan_finished_at: MaxLatencyMetric,
}

impl TaskDataMetrics {
    pub(super) fn new(query_start_time_ns: usize) -> Self {
        let plan_added_at = MaxLatencyMetric::default();
        plan_added_at.add_duration(Duration::from_nanos(
            now_ns::<u64>().saturating_sub(query_start_time_ns as u64),
        ));
        Self {
            query_start_time_ns,
            plan_added_at,
            plan_finished_at: MaxLatencyMetric::default(),
            plan_executed_at: MaxLatencyMetric::default(),
        }
    }

    pub(super) fn mark_execution_started_once(&self) {
        if self.plan_executed_at.value() == 0 {
            self.plan_executed_at.add_duration(Duration::from_nanos(
                now_ns::<u64>().saturating_sub(self.query_start_time_ns as u64),
            ))
        }
    }

    pub(super) fn mark_execution_finished(&self) {
        self.plan_finished_at.add_duration(Duration::from_nanos(
            now_ns::<u64>().saturating_sub(self.query_start_time_ns as u64),
        ))
    }

    pub(super) fn to_metrics_set(&self) -> MetricsSet {
        let mut metrics_set = MetricsSet::new();
        metrics_set.push(max_latency_metric(
            PLAN_ADDED_AT_METRIC,
            &self.plan_added_at,
        ));
        metrics_set.push(max_latency_metric(
            PLAN_EXECUTED_AT_METRIC,
            &self.plan_executed_at,
        ));
        metrics_set.push(max_latency_metric(
            PLAN_FINISHED_AT_METRIC,
            &self.plan_finished_at,
        ));

        metrics_set
    }
}

fn max_latency_metric(name: &'static str, value: &MaxLatencyMetric) -> Arc<Metric> {
    Arc::new(Metric::new(
        MetricValue::Custom {
            name: Cow::Borrowed(name),
            value: Arc::new(MaxLatencyMetric::from_nanos(value.value())),
        },
        None,
    ))
}

impl TaskData {
    /// Whether nothing is left to do for the task: all of its partition streams ended, failed or
    /// were dropped. False while a partition was not executed yet.
    pub(super) fn ended(&self) -> bool {
        self.final_plan
            .get()
            .and_then(|plan| plan.as_ref().ok())
            .is_some_and(|plan| {
                let partition_count = plan.properties().partitioning.partition_count();
                self.outcome_tracker.all_closed(partition_count)
            })
    }

    pub(crate) fn plan(&self, producer_head: ProducerHead) -> Result<Arc<dyn ExecutionPlan>> {
        let result = self.final_plan.get_or_init(|| {
            let producer_head =
                producer_head.ensure_decoded(self.base_plan.schema(), &self.task_ctx)?;
            let bounded = producer_head.bounded();

            let head = producer_head.insert(Arc::clone(&self.base_plan))?;
            // An unordered hash or range head copies each output's rows into batches of their
            // own; its outputs are coalesced by bytes where they are sent (`Worker::execute_task`).
            Ok(crate::execution_plans::producer_head(head, bounded)?)
        });
        match result {
            Ok(plan) => Ok(Arc::clone(plan)),
            Err(err) => Err(DataFusionError::Shared(Arc::clone(err))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn partitions_are_closed_once_each_stream_ended_or_was_dropped() {
        let tracker = Arc::new(TaskOutcomeTracker::default());

        let read_whole = tracker.track_open(stream::iter([1, 2]));
        assert_eq!(read_whole.collect::<Vec<_>>().await, [1, 2]);
        assert!(tracker.all_closed(1));

        // As the consumer does once a LIMIT is satisfied.
        let mut cut_short = Box::pin(tracker.track_open(stream::iter([1, 2])));
        assert_eq!(cut_short.next().await, Some(1));
        assert!(!tracker.all_closed(2));
        drop(cut_short);
        assert!(tracker.all_closed(2));

        // A third partition that nobody executed.
        assert!(!tracker.all_closed(3));
    }
}
