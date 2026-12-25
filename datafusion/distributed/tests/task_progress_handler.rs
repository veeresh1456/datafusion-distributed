#[cfg(all(feature = "integration", test))]
mod tests {
    use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch};
    use datafusion::common::Result;
    use datafusion::common::runtime::SpawnedTask;
    use datafusion::physical_plan::metrics::{Count, Metric, MetricValue, MetricsSet};
    use datafusion::physical_plan::{ExecutionPlanProperties, execute_stream};
    use datafusion_distributed::test_utils::in_memory_channel_resolver::start_configured_in_memory_context;
    use datafusion_distributed::test_utils::mock_exec::MockExec;
    use datafusion_distributed::test_utils::parquet::register_parquet_tables;
    use datafusion_distributed::test_utils::session_context::register_temp_parquet_table;
    use datafusion_distributed::{
        DefaultSessionBuilder, DistributedExt, DistributedTaskContext,
        MappedWorkerSessionBuilderExt, TaskProgressEvent, TaskProgressEventResponse,
        TaskProgressExt, TaskReport, TaskReportEvent, TaskReportHandler, WorkerPlanRewriteEvent,
        WorkerPlanRewriteEventResponse, assert_snapshot,
    };
    use futures::StreamExt;
    use std::borrow::Cow;
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tokio::sync::watch;
    use tokio::time::timeout;

    /// With metrics collection off, each task's counts still reach the coordinator: its channel
    /// opens, its last sample arrives, and its channel closes, in that order. Periodic samples
    /// depend on timing, so they are left out of the snapshot.
    #[tokio::test]
    async fn each_task_reports_its_last_sample_with_metrics_collection_off()
    -> Result<(), Box<dyn Error>> {
        let session_builder = DefaultSessionBuilder.map(|builder| {
            Ok(builder
                .with_distributed_task_progress_handler(|ev: TaskProgressEvent<'_>| {
                    Ok(TaskProgressEventResponse::new(tasks_metric(ev.finished)))
                })
                .build())
        });
        let mut ctx = start_configured_in_memory_context(3, session_builder, |worker| worker).await;
        let reports = RecordedReports::default();
        let config = ctx.state_ref();
        let mut config = config.write();
        config
            .config_mut()
            .set_distributed_task_report_handler(reports.recorder());
        drop(config);
        ctx.set_distributed_metrics_collection(false)?;
        register_parquet_tables(&ctx).await?;

        ctx.sql(r#"SELECT count(*), "RainToday" FROM weather GROUP BY "RainToday""#)
            .await?
            .collect()
            .await?;

        let lines = reports.wait_for(|lines| lines.matches("Closed").count() == 6).await;
        let lines = lines.replace("Progress finished=false last_samples=0, ", "");
        assert_snapshot!(lines, @"
        stage 1 task 0: Opened, Progress finished=true last_samples=1, Closed
        stage 1 task 1: Opened, Progress finished=true last_samples=1, Closed
        stage 1 task 2: Opened, Progress finished=true last_samples=1, Closed
        stage 2 task 0: Opened, Progress finished=true last_samples=1, Closed
        stage 2 task 1: Opened, Progress finished=true last_samples=1, Closed
        stage 2 task 2: Opened, Progress finished=true last_samples=1, Closed
        ");
        Ok(())
    }

    /// flights_1m is a single file, so task 0 reads all of its rows. Holding the query's stream
    /// after one batch keeps task 0 running, and its periodic sample arrives before it closes.
    #[tokio::test]
    async fn a_running_task_reports_before_it_finishes() -> Result<(), Box<dyn Error>> {
        let session_builder = DefaultSessionBuilder.map(|builder| {
            Ok(builder
                .with_distributed_task_progress_handler(|ev: TaskProgressEvent<'_>| {
                    Ok(TaskProgressEventResponse::new(tasks_metric(ev.finished)))
                })
                .build())
        });
        let ctx = start_configured_in_memory_context(3, session_builder, |worker| worker).await;
        let reports = RecordedReports::default();
        let config = ctx.state_ref();
        let mut config = config.write();
        config
            .config_mut()
            .set_distributed_task_report_handler(reports.recorder());
        drop(config);
        register_parquet_tables(&ctx).await?;

        let plan = ctx
            .sql("SELECT * FROM flights_1m")
            .await?
            .create_physical_plan()
            .await?;
        let mut stream = execute_stream(plan, ctx.task_ctx())?;
        stream.next().await.transpose()?;

        let running = reports
            .wait_for(|lines| lines.contains("stage 1 task 0: Opened, Progress"))
            .await;
        let task_0 = running
            .lines()
            .filter(|line| line.starts_with("stage 1 task 0"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_snapshot!(task_0, @"stage 1 task 0: Opened, Progress finished=false last_samples=0");
        drop(stream);
        Ok(())
    }

    /// Task 0 waits at a gate that never opens, so tasks 1 and 2 end while the query runs on.
    #[tokio::test]
    async fn a_task_reports_its_end_while_the_query_runs_on() -> Result<(), Box<dyn Error>> {
        let session_builder = DefaultSessionBuilder.map(|builder| {
            Ok(builder
                .with_distributed_worker_plan_rewrite_handler(hold_task_0)
                .with_distributed_task_progress_handler(|ev: TaskProgressEvent<'_>| {
                    Ok(TaskProgressEventResponse::new(match ev.ended {
                        true => tasks_metric(ev.finished),
                        false => MetricsSet::new(),
                    }))
                })
                .build())
        });
        let ctx = start_configured_in_memory_context(3, session_builder, |worker| worker).await;
        let reports = RecordedReports::default();
        let config = ctx.state_ref();
        let mut config = config.write();
        config
            .config_mut()
            .set_distributed_task_report_handler(reports.recorder());
        drop(config);
        let ids = Arc::new(Int32Array::from_iter_values(0..100)) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)])?;
        register_temp_parquet_table("ids", batch.schema(), vec![batch], &ctx).await?;

        // One small file without an order is read in one piece, by the coordinator alone.
        let query = ctx.sql("SELECT id FROM ids WHERE id > 0 ORDER BY id").await?;
        let _running = SpawnedTask::spawn(query.collect());

        let ended = |task: usize, lines: &str| {
            lines.contains(&format!(
                "stage 1 task {task}: Opened, Progress finished=false"
            ))
        };
        let lines = reports
            .wait_for(|lines| ended(1, lines) && ended(2, lines))
            .await;
        assert!(!ended(0, &lines), "{lines}");
        assert!(!lines.contains("Closed"), "{lines}");
        Ok(())
    }

    /// Replaces the plan of task 0 by one whose partitions wait for ever.
    fn hold_task_0(ev: WorkerPlanRewriteEvent<'_>) -> Result<WorkerPlanRewriteEventResponse> {
        let task = ev.session_config.get_extension::<DistributedTaskContext>();
        if task.is_none_or(|task| task.task_index != 0) {
            return Ok(WorkerPlanRewriteEventResponse::new(ev.plan));
        }
        let partitions = ev.plan.output_partitioning().partition_count();
        let data = (0..partitions).map(|_| vec![]).collect();
        let held = MockExec::new_partitioned(data, ev.plan.schema())
            .with_gate(Arc::default(), Arc::default());
        Ok(WorkerPlanRewriteEventResponse::new(Arc::new(held)))
    }

    /// One Count, `last_samples`: 1 in a task's last sample, 0 before it.
    fn tasks_metric(finished: bool) -> MetricsSet {
        let count = Count::new();
        count.add(usize::from(finished));
        let mut metrics = MetricsSet::new();
        metrics.push(Arc::new(Metric::new(
            MetricValue::Count {
                name: Cow::Borrowed("last_samples"),
                count,
            },
            None,
        )));
        metrics
    }

    /// Records the reports the coordinator hears, in arrival order per task.
    #[derive(Clone, Default)]
    struct RecordedReports {
        reports: Arc<Mutex<BTreeMap<String, Vec<String>>>>,
        changed: Arc<watch::Sender<()>>,
    }

    impl RecordedReports {
        fn recorder(&self) -> impl TaskReportHandler {
            let this = self.clone();
            move |ev: TaskReportEvent<'_>| -> Result<()> {
                let report = match ev.report {
                    TaskReport::Opened => "Opened".to_string(),
                    TaskReport::Progress { metrics, finished } => format!(
                        "Progress finished={finished} last_samples={}",
                        metrics
                            .sum_by_name("last_samples")
                            .map_or(0, |v| v.as_usize())
                    ),
                    TaskReport::Closed => "Closed".to_string(),
                    other => format!("{other:?}"),
                };
                let task = format!(
                    "stage {} task {}",
                    ev.task_key.stage_id, ev.task_key.task_number
                );
                this.reports
                    .lock()
                    .unwrap()
                    .entry(task)
                    .or_default()
                    .push(report);
                this.changed.send_replace(());
                Ok(())
            }
        }

        /// Waits until the lines, one per task, satisfy `done`, and returns them. Reports arrive
        /// on the coordinator's channel readers, which may still be running when the query
        /// returns.
        async fn wait_for(&self, done: impl Fn(&str) -> bool) -> String {
            let mut rx = self.changed.subscribe();
            timeout(Duration::from_secs(10), async {
                loop {
                    let lines = self.render();
                    if done(&lines) {
                        return lines;
                    }
                    let _ = rx.changed().await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for task reports:\n{}", self.render()))
        }

        fn render(&self) -> String {
            self.reports
                .lock()
                .unwrap()
                .iter()
                .map(|(task, reports)| format!("{task}: {}", reports.join(", ")))
                .collect::<Vec<_>>()
                .join("\n")
        }
    }
}
