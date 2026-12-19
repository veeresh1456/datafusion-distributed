use crate::events::{TASK_PROGRESS_INTERVAL, TaskProgressHandlers};
use crate::metrics::df_metrics_set_to_proto;
use crate::metrics::generated::metrics as pb;
use crate::{DistributedTaskContext, TaskKey, TaskProgress};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricsSet;
use std::sync::Arc;
use tokio::sync::mpsc::Sender;
use tokio::time::{Interval, MissedTickBehavior, interval};

/// Samples a task's progress with its worker's [crate::TaskProgressHandler]s and sends the
/// samples that changed to the coordinator.
pub(super) struct ProgressSampler {
    key: TaskKey,
    d_ctx: DistributedTaskContext,
    task_ctx: Arc<TaskContext>,
    /// Absent when no handler is registered: the task is then never sampled.
    interval: Option<Interval>,
    /// The last sample sent, encoded, so that a handler returning live counters still compares
    /// by value.
    last: pb::MetricsSet,
    tx: Sender<TaskProgress>,
}

impl ProgressSampler {
    pub(super) fn new(
        key: TaskKey,
        d_ctx: DistributedTaskContext,
        task_ctx: Arc<TaskContext>,
        tx: Sender<TaskProgress>,
    ) -> Self {
        let interval = TaskProgressHandlers::any(task_ctx.session_config()).then(|| {
            let mut ticks = interval(TASK_PROGRESS_INTERVAL);
            ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
            ticks
        });
        Self {
            key,
            d_ctx,
            task_ctx,
            interval,
            last: pb::MetricsSet::default(),
            tx,
        }
    }

    /// Resolves at the next sample time. Never resolves when no handler is registered.
    pub(super) async fn tick(&mut self) {
        match &mut self.interval {
            Some(interval) => {
                interval.tick().await;
            }
            None => std::future::pending().await,
        }
    }

    /// Sends the task's counts if they changed since the last sample sent. A sample is skipped
    /// while the coordinator has not read the previous one: the next one carries newer totals.
    pub(super) fn sample(&mut self, plan: &Arc<dyn ExecutionPlan>) {
        let metrics = self.handle(plan, false);
        let encoded = df_metrics_set_to_proto(&metrics).ok();
        if encoded.as_ref() == Some(&self.last) {
            return;
        }
        let progress = TaskProgress {
            metrics,
            finished: false,
        };
        if self.tx.try_send(progress).is_ok()
            && let Some(encoded) = encoded
        {
            self.last = encoded;
        }
    }

    /// Sends the task's last sample, changed or not, so that the coordinator knows the task's
    /// counts are final.
    pub(super) async fn finish(mut self, plan: &Arc<dyn ExecutionPlan>) {
        if self.interval.take().is_none() {
            return;
        }
        let progress = TaskProgress {
            metrics: self.handle(plan, true),
            finished: true,
        };
        // A send error means the coordinator is gone, and nobody is left to tell.
        let _ = self.tx.send(progress).await;
    }

    fn handle(&self, plan: &Arc<dyn ExecutionPlan>, finished: bool) -> MetricsSet {
        TaskProgressHandlers::handle(
            plan,
            self.key,
            self.d_ctx,
            self.task_ctx.session_config(),
            finished,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DistributedExt, TaskProgressEvent, TaskProgressEventResponse, TaskProgressHandler,
    };
    use datafusion::arrow::datatypes::Schema;
    use datafusion::common::Result;
    use datafusion::physical_plan::metrics::{Count, Metric, MetricValue};
    use datafusion::physical_plan::placeholder_row::PlaceholderRowExec;
    use datafusion::prelude::SessionConfig;
    use std::borrow::Cow;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::mpsc::channel;
    use tokio::sync::mpsc::error::TryRecvError;
    use uuid::Uuid;

    /// Reports `rows_read`, a counter the test moves, through the same live `Count` every time,
    /// as an operator's metrics would be: the sampler must compare values, not instances.
    fn live_count(rows_read: Arc<AtomicUsize>) -> impl TaskProgressHandler {
        let count = Count::new();
        move |_ev: TaskProgressEvent<'_>| -> Result<TaskProgressEventResponse> {
            count.add(rows_read.load(Ordering::Relaxed) - count.value());
            Ok(TaskProgressEventResponse::new(rows_read_metrics(count.clone())))
        }
    }

    /// Reports `rows_read` through a new `Count` each time, a snapshot.
    fn snapshot(rows_read: Arc<AtomicUsize>) -> impl TaskProgressHandler {
        move |_ev: TaskProgressEvent<'_>| -> Result<TaskProgressEventResponse> {
            let count = Count::new();
            count.add(rows_read.load(Ordering::Relaxed));
            Ok(TaskProgressEventResponse::new(rows_read_metrics(count)))
        }
    }

    fn rows_read_metrics(count: Count) -> MetricsSet {
        let mut metrics = MetricsSet::new();
        metrics.push(Arc::new(Metric::new(
            MetricValue::Count {
                name: Cow::Borrowed("rows_read"),
                count,
            },
            None,
        )));
        metrics
    }

    fn sampler(handler: impl TaskProgressHandler) -> (ProgressSampler, Receiver) {
        let config = SessionConfig::new().with_distributed_task_progress_handler(handler);
        let task_ctx = Arc::new(TaskContext::default().with_session_config(config));
        let (tx, rx) = channel(1);
        (ProgressSampler::new(key(), d_ctx(), task_ctx, tx), rx)
    }

    fn key() -> TaskKey {
        TaskKey {
            query_id: Uuid::nil(),
            stage_id: 1,
            task_number: 0,
        }
    }

    fn d_ctx() -> DistributedTaskContext {
        DistributedTaskContext {
            task_index: 0,
            task_count: 1,
        }
    }

    type Receiver = tokio::sync::mpsc::Receiver<TaskProgress>;

    fn rows_read(progress: &TaskProgress) -> Option<usize> {
        progress.metrics.sum_by_name("rows_read").map(|v| v.as_usize())
    }

    fn plan() -> Arc<dyn ExecutionPlan> {
        Arc::new(PlaceholderRowExec::new(Arc::new(Schema::empty())))
    }

    #[tokio::test]
    async fn a_sample_is_sent_only_when_its_counts_change() {
        let counter = Arc::new(AtomicUsize::new(5));
        let (mut sampler, mut rx) = sampler(live_count(Arc::clone(&counter)));
        let plan = plan();

        sampler.sample(&plan);
        let first = rx.try_recv().expect("the first sample is sent");
        assert_eq!((rows_read(&first), first.finished), (Some(5), false));

        sampler.sample(&plan);
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));

        counter.store(8, Ordering::Relaxed);
        sampler.sample(&plan);
        let changed = rx.try_recv().expect("a changed sample is sent");
        assert_eq!((rows_read(&changed), changed.finished), (Some(8), false));
    }

    #[tokio::test]
    async fn a_sample_the_coordinator_has_not_read_holds_back_the_next() {
        let counter = Arc::new(AtomicUsize::new(1));
        let (mut sampler, mut rx) = sampler(snapshot(Arc::clone(&counter)));
        let plan = plan();

        sampler.sample(&plan);
        counter.store(2, Ordering::Relaxed);
        sampler.sample(&plan);
        counter.store(3, Ordering::Relaxed);
        let unread = rx.try_recv().expect("the first sample is queued");
        assert_eq!(rows_read(&unread), Some(1));

        // The skipped sample was not recorded as sent, so the next one carries the newest total.
        sampler.sample(&plan);
        let next = rx.try_recv().expect("the next sample is sent");
        assert_eq!(rows_read(&next), Some(3));
    }

    #[tokio::test]
    async fn the_last_sample_is_sent_even_when_unchanged() {
        let counter = Arc::new(AtomicUsize::new(4));
        let (mut sampler, mut rx) = sampler(snapshot(Arc::clone(&counter)));
        let plan = plan();

        sampler.sample(&plan);
        rx.try_recv().expect("the first sample is sent");
        sampler.finish(&plan).await;
        let last = rx.try_recv().expect("the last sample is sent");
        assert_eq!((rows_read(&last), last.finished), (Some(4), true));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));
    }

    #[tokio::test]
    async fn a_task_without_handlers_sends_nothing() {
        let (tx, mut rx) = channel(1);
        let sampler = ProgressSampler::new(key(), d_ctx(), Arc::new(TaskContext::default()), tx);
        sampler.finish(&plan()).await;
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));
    }
}
