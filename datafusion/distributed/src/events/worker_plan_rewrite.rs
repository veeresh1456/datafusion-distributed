use super::common::EventHandlerChain;
use async_trait::async_trait;
use datafusion::error::Result;
use datafusion::execution::config::SessionConfig;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricsSet;
use std::sync::Arc;

/// Information supplied while rewriting a decoded worker stage plan before registration.
pub struct WorkerPlanRewriteEvent<'a> {
    /// The worker-local plan. Each handler receives the plan returned by the previous handler.
    pub plan: Arc<dyn ExecutionPlan>,
    /// The configuration of the worker session that will execute the plan.
    pub session_config: &'a SessionConfig,
}

/// Collects the metrics of a finished task whose plan was rewritten with another topology.
///
/// It is called once, with the plan the task executed, whose head node may differ from the
/// rewritten plan's. It returns one [`MetricsSet`] for each node of the plan the handler received,
/// in the order in which [`crate::apply_with_dt_ctx`] visits them with the task's
/// [`crate::DistributedTaskContext`], which is an extension of the worker's [`SessionConfig`].
/// Returning no sets at all reports the task without plan metrics.
pub type PlanMetricsCollector =
    Box<dyn FnOnce(&Arc<dyn ExecutionPlan>) -> Vec<MetricsSet> + Send + 'static>;

/// The worker-local plan produced by a [`WorkerPlanRewriteHandler`].
pub struct WorkerPlanRewriteEventResponse {
    /// The original or transformed plan. If transformed, the plan needs to maintain the same
    /// topology, unless [`Self::plan_metrics`] is set.
    pub plan: Arc<dyn ExecutionPlan>,
    /// Collects the task's metrics in place of a walk over the executed plan. The coordinator
    /// assigns a task's metrics to the nodes of its own plan by position, so a handler that adds
    /// or removes nodes needs to say which metrics belong to which received node.
    pub plan_metrics: Option<PlanMetricsCollector>,
}

impl WorkerPlanRewriteEventResponse {
    /// Returns a response containing the rewritten worker-local plan.
    pub fn new(plan: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            plan,
            plan_metrics: None,
        }
    }

    /// Collects the task's metrics with the provided function, for a rewrite that adds or removes
    /// nodes.
    pub fn with_plan_metrics(
        mut self,
        plan_metrics: impl FnOnce(&Arc<dyn ExecutionPlan>) -> Vec<MetricsSet> + Send + 'static,
    ) -> Self {
        self.plan_metrics = Some(Box::new(plan_metrics));
        self
    }
}

/// Rewrites a decoded worker-local plan before it is registered for execution.
///
/// Every registered handler runs in registration order and receives the plan returned by the
/// previous handler. Returning an error aborts plan registration.
///
/// If several handlers return a [`PlanMetricsCollector`], the last one is used, so only one
/// handler of a session should change the plan's topology.
///
/// The handler is `async` so implementations can perform setup work that needs to make network
/// or I/O calls before the plan executes.
#[async_trait]
pub trait WorkerPlanRewriteHandler: Send + Sync + 'static {
    /// Returns the plan to pass to the next handler.
    async fn handle(
        &self,
        ev: WorkerPlanRewriteEvent<'_>,
    ) -> Result<WorkerPlanRewriteEventResponse>;
}

#[async_trait]
impl<F> WorkerPlanRewriteHandler for F
where
    F: Send + Sync + 'static,
    F: for<'a> Fn(WorkerPlanRewriteEvent<'a>) -> Result<WorkerPlanRewriteEventResponse>,
{
    async fn handle(
        &self,
        ev: WorkerPlanRewriteEvent<'_>,
    ) -> Result<WorkerPlanRewriteEventResponse> {
        self(ev)
    }
}

#[async_trait]
impl WorkerPlanRewriteHandler for Arc<dyn WorkerPlanRewriteHandler> {
    async fn handle(
        &self,
        ev: WorkerPlanRewriteEvent<'_>,
    ) -> Result<WorkerPlanRewriteEventResponse> {
        self.as_ref().handle(ev).await
    }
}

pub(crate) type WorkerPlanRewriteHandlers = EventHandlerChain<dyn WorkerPlanRewriteHandler>;

impl WorkerPlanRewriteHandlers {
    pub(crate) async fn handle(
        ev: WorkerPlanRewriteEvent<'_>,
    ) -> Result<WorkerPlanRewriteEventResponse> {
        let WorkerPlanRewriteEvent {
            mut plan,
            session_config,
        } = ev;
        let mut plan_metrics = None;
        if let Some(handlers) = session_config.get_extension::<WorkerPlanRewriteHandlers>() {
            for handler in handlers.iter() {
                let response = handler
                    .handle(WorkerPlanRewriteEvent {
                        plan,
                        session_config,
                    })
                    .await?;
                plan = response.plan;
                plan_metrics = response.plan_metrics.or(plan_metrics);
            }
        }
        Ok(WorkerPlanRewriteEventResponse { plan, plan_metrics })
    }
}
