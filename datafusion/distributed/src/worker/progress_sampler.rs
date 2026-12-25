use crate::events::{TASK_PROGRESS_INTERVAL, TaskProgressHandlers};
use crate::{DistributedTaskContext, TaskKey, TaskProgress};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricsSet;
use std::sync::Arc;
use tokio::sync::mpsc::Sender;
use tokio::time::{Interval, MissedTickBehavior, interval};

/// Samples a task's progress with its worker's [crate::TaskProgressHandler]s and sends the
/// samples they fill to the coordinator. A handler returns no metrics when nothing changed, so
/// the sampler neither compares nor encodes anything it doesn't send.
pub(super) struct ProgressSampler {
    key: TaskKey,
    d_ctx: DistributedTaskContext,
    task_ctx: Arc<TaskContext>,
    /// Absent when no handler is registered: the task is then never sampled.
    interval: Option<Interval>,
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

    /// Sends the task's sample unless it is empty. No sample is taken while the coordinator has not
    /// read the previous one, so whatever a handler returns is sent: the next one carries newer
    /// totals.
    pub(super) fn sample(&mut self, plan: &Arc<dyn ExecutionPlan>, ended: bool) {
        let Ok(place) = self.tx.try_reserve() else {
            return;
        };
        let metrics = self.handle(plan, false, ended);
        if metrics.iter().next().is_none() {
            return;
        }
        place.send(TaskProgress {
            metrics,
            finished: false,
        });
    }

    /// Sends the task's last sample, empty or not, so that the coordinator knows the task's
    /// counts are final.
    pub(super) async fn finish(mut self, plan: &Arc<dyn ExecutionPlan>, ended: bool) {
        if self.interval.take().is_none() {
            return;
        }
        let progress = TaskProgress {
            metrics: self.handle(plan, true, ended),
            finished: true,
        };
        // A send error means the coordinator is gone, and nobody is left to tell.
        let _ = self.tx.send(progress).await;
    }

    fn handle(&self, plan: &Arc<dyn ExecutionPlan>, finished: bool, ended: bool) -> MetricsSet {
        TaskProgressHandlers::handle(
            plan,
            self.key,
            self.d_ctx,
            self.task_ctx.session_config(),
            finished,
            ended,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        TaskProgressEvent, TaskProgressEventResponse, TaskProgressExt, TaskProgressHandler,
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

    /// Reports `rows_read`, a counter the test moves, or no metrics while it is 0: nothing new.
    fn counter(rows_read: Arc<AtomicUsize>) -> impl TaskProgressHandler {
        move |_ev: TaskProgressEvent<'_>| -> Result<TaskProgressEventResponse> {
            let count = Count::new();
            count.add(rows_read.load(Ordering::Relaxed));
            let metrics = match count.value() {
                0 => MetricsSet::new(),
                _ => rows_read_metrics(count),
            };
            Ok(TaskProgressEventResponse::new(metrics))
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
    async fn an_empty_sample_is_not_sent() {
        let rows = Arc::new(AtomicUsize::new(0));
        let (mut sampler, mut rx) = sampler(counter(Arc::clone(&rows)));
        let plan = plan();

        sampler.sample(&plan, false);
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));

        rows.store(5, Ordering::Relaxed);
        sampler.sample(&plan, false);
        let sent = rx.try_recv().expect("a filled sample is sent");
        assert_eq!((rows_read(&sent), sent.finished), (Some(5), false));
    }

    #[tokio::test]
    async fn a_sample_the_coordinator_has_not_read_drops_the_next() {
        let rows = Arc::new(AtomicUsize::new(1));
        let (mut sampler, mut rx) = sampler(counter(Arc::clone(&rows)));
        let plan = plan();

        sampler.sample(&plan, false);
        rows.store(2, Ordering::Relaxed);
        sampler.sample(&plan, false);
        rows.store(3, Ordering::Relaxed);
        let unread = rx.try_recv().expect("the first sample is queued");
        assert_eq!(rows_read(&unread), Some(1));

        sampler.sample(&plan, false);
        let next = rx.try_recv().expect("the next sample is sent");
        assert_eq!(rows_read(&next), Some(3));
    }

    /// The handler returns what is new since it was asked, so a sample lost would never be told.
    #[tokio::test]
    async fn a_handler_is_not_asked_while_its_sample_is_unread() {
        let new_rows = Arc::new(AtomicUsize::new(1));
        let (mut sampler, mut rx) = sampler({
            let new_rows = Arc::clone(&new_rows);
            move |_ev: TaskProgressEvent<'_>| -> Result<TaskProgressEventResponse> {
                let count = Count::new();
                count.add(new_rows.swap(0, Ordering::Relaxed));
                Ok(TaskProgressEventResponse::new(rows_read_metrics(count)))
            }
        });
        let plan = plan();

        sampler.sample(&plan, false);
        new_rows.store(2, Ordering::Relaxed);
        sampler.sample(&plan, false);
        let unread = rx.try_recv().expect("the first sample is queued");
        assert_eq!(rows_read(&unread), Some(1));

        sampler.sample(&plan, false);
        let next = rx.try_recv().expect("the next sample is sent");
        assert_eq!(rows_read(&next), Some(2));
    }

    #[tokio::test]
    async fn the_last_sample_is_sent_even_when_empty() {
        let rows = Arc::new(AtomicUsize::new(0));
        let (sampler, mut rx) = sampler(counter(Arc::clone(&rows)));
        sampler.finish(&plan(), false).await;
        let last = rx.try_recv().expect("the last sample is sent");
        assert_eq!((rows_read(&last), last.finished), (None, true));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));
    }

    #[tokio::test]
    async fn a_task_without_handlers_sends_nothing() {
        let (tx, mut rx) = channel(1);
        let sampler = ProgressSampler::new(key(), d_ctx(), Arc::new(TaskContext::default()), tx);
        sampler.finish(&plan(), false).await;
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));
    }
}
