use super::common::EventHandlerChain;
use datafusion::error::Result;
use datafusion::execution::config::SessionConfig;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricsSet;
use std::sync::Arc;
use std::time::Duration;

use crate::{DistributedTaskContext, TaskKey};

/// How often a worker samples a running task's progress: ClickHouse's `interactive_delay`
/// default.
pub(crate) const TASK_PROGRESS_INTERVAL: Duration = Duration::from_millis(100);

/// Information supplied when a worker samples a task's progress.
pub struct TaskProgressEvent<'a> {
    /// The worker-local plan. Before the task starts executing, this is the plan as decoded.
    pub plan: &'a Arc<dyn ExecutionPlan>,
    /// This task's full key, including its query id.
    pub task_key: TaskKey,
    /// Which task of the stage this is, and how many tasks the stage has.
    pub task_context: DistributedTaskContext,
    /// The configuration of the worker session that executes the plan.
    pub session_config: &'a SessionConfig,
    /// Whether this is the task's last sample, taken when the coordinator closes its channel,
    /// which is when the whole query ends.
    pub finished: bool,
    /// Whether the task has no output left to give: every partition stream ended, failed or was
    /// dropped by its consumer, as when a `LIMIT` is satisfied. Below a dropped stream, operators
    /// with tasks of their own may still read and compute until the query ends, so the task's
    /// counts may still change. It is usually set in periodic samples, as the rest of the query
    /// runs on, and stays set. False while a partition was not executed yet, so a task with a
    /// partition that nobody reads never sets it.
    pub ended: bool,
}

/// The counts produced by a [`TaskProgressHandler`].
pub struct TaskProgressEventResponse {
    /// The task's counts so far. They are sent as they are, so they should be totals, not deltas.
    pub metrics: MetricsSet,
}

impl TaskProgressEventResponse {
    /// Returns a response carrying the given counts.
    pub fn new(metrics: MetricsSet) -> Self {
        Self { metrics }
    }
}

/// Samples a task's progress on its worker, every 100 ms while the task's channel is open and
/// once more when the coordinator closes it.
///
/// Every registered handler runs, and the metrics they return are sent together to the
/// coordinator, whether or not `DistributedConfig.collect_metrics` is enabled. A handler returns
/// no metrics when nothing changed: a periodic sample with none is not sent, and the last sample
/// always is. No periodic sample is taken while the coordinator has not read the previous one, so
/// what a handler returns is always sent. A handler returning an error contributes nothing. A task
/// whose plan could not be set up is never sampled.
///
/// The handler is not `async`: it runs inline, so it must not wait on I/O.
pub trait TaskProgressHandler: Send + Sync + 'static {
    /// Returns the task's counts so far.
    fn handle(&self, ev: TaskProgressEvent<'_>) -> Result<TaskProgressEventResponse>;
}

impl<F> TaskProgressHandler for F
where
    F: Send + Sync + 'static,
    F: for<'a> Fn(TaskProgressEvent<'a>) -> Result<TaskProgressEventResponse>,
{
    fn handle(&self, ev: TaskProgressEvent<'_>) -> Result<TaskProgressEventResponse> {
        self(ev)
    }
}

impl TaskProgressHandler for Arc<dyn TaskProgressHandler> {
    fn handle(&self, ev: TaskProgressEvent<'_>) -> Result<TaskProgressEventResponse> {
        self.as_ref().handle(ev)
    }
}

pub(crate) type TaskProgressHandlers = EventHandlerChain<dyn TaskProgressHandler>;

impl TaskProgressHandlers {
    /// Whether any handler is registered, so the worker samples the task at all.
    pub(crate) fn any(session_config: &SessionConfig) -> bool {
        session_config.get_extension::<Self>().is_some()
    }

    pub(crate) fn handle(
        plan: &Arc<dyn ExecutionPlan>,
        task_key: TaskKey,
        task_context: DistributedTaskContext,
        session_config: &SessionConfig,
        finished: bool,
        ended: bool,
    ) -> MetricsSet {
        let mut metrics = MetricsSet::new();
        let Some(handlers) = session_config.get_extension::<Self>() else {
            return metrics;
        };
        for handler in handlers.iter() {
            let ev = TaskProgressEvent {
                plan,
                task_key,
                task_context,
                session_config,
                finished,
                ended,
            };
            if let Ok(response) = handler.handle(ev) {
                metrics.extend(response.metrics);
            }
        }
        metrics
    }
}

/// What the coordinator heard from one task.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum TaskReport<'a> {
    /// The coordinator opened the task's channel. One `Closed` follows, whatever happens.
    Opened,
    /// The worker's [`TaskProgressHandler`]s sampled the task. `finished` marks the last sample.
    Progress {
        metrics: &'a MetricsSet,
        finished: bool,
    },
    /// The task's channel closed, after its last sample or, if the worker failed or was cut
    /// off, without it.
    Closed,
}

/// Information supplied when the coordinator hears from a task.
pub struct TaskReportEvent<'a> {
    /// The task's full key, including its query id.
    pub task_key: TaskKey,
    /// The configuration of the coordinating session that runs the query.
    pub session_config: &'a SessionConfig,
    /// What was heard.
    pub report: TaskReport<'a>,
}

/// Runs on the coordinator for each [`TaskReport`] of each task.
///
/// Register it on the coordinating session. It runs inline on the task's channel reader, so it
/// must not wait on I/O. Returning an error affects neither the query nor the other handlers.
pub trait TaskReportHandler: Send + Sync + 'static {
    /// Receives one report.
    fn handle(&self, ev: TaskReportEvent<'_>) -> Result<()>;
}

impl<F> TaskReportHandler for F
where
    F: Send + Sync + 'static,
    F: for<'a> Fn(TaskReportEvent<'a>) -> Result<()>,
{
    fn handle(&self, ev: TaskReportEvent<'_>) -> Result<()> {
        self(ev)
    }
}

impl TaskReportHandler for Arc<dyn TaskReportHandler> {
    fn handle(&self, ev: TaskReportEvent<'_>) -> Result<()> {
        self.as_ref().handle(ev)
    }
}

pub(crate) type TaskReportHandlers = EventHandlerChain<dyn TaskReportHandler>;

impl TaskReportHandlers {
    pub(crate) fn handle(session_config: &SessionConfig, task_key: TaskKey, report: TaskReport) {
        let Some(handlers) = session_config.get_extension::<Self>() else {
            return;
        };
        for handler in handlers.iter() {
            let _ = handler.handle(TaskReportEvent {
                task_key,
                session_config,
                report,
            });
        }
    }
}
