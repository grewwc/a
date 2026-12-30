use super::*;
use rust_tools::commonw::{FastMap, FastSet};

/// After a successful spawn, writes a placeholder audit record (delivered_at=0); when the result
/// is delivered, `record_delivered_task_evidence` overwrites the status fields for the same
/// task_id. These records describe when the current agent spawned a subagent and which
/// agent/model it selected. The write is best-effort: failure does not block the spawn.
pub(super) fn record_subagent_spawn_audit(task_id: &str, prepared: &PreparedSubagentTask) {
    let Some(context) = crate::ai::driver::runtime_ctx::try_current() else {
        return;
    };
    let _ = crate::ai::history::record_task_spawn_audit(
        context.app_proto.config.history_file.as_path(),
        &context.app_proto.session_id,
        task_id,
        &prepared.description,
        &prepared.agent_name,
        prepared.execution_model(),
    );
}

/// Persist a terminal status for a task whose result is not collected.
///
/// Cancellation, wall-clock reaping, and turn wrap-up know the terminal state before
/// `task_wait` runs. Recording it keeps `task_audit` accurate when the turn ends first;
/// the ledger row remains undelivered, so it is not treated as pending evidence.
pub(super) fn record_uncollected_terminal_status(session_id: &str, task_id: &str, status: &str) {
    if session_id.is_empty() {
        return;
    }
    let Some(context) = crate::ai::driver::runtime_ctx::try_current() else {
        return;
    };
    let _ = crate::ai::history::record_uncollected_task_terminal_status(
        context.app_proto.config.history_file.as_path(),
        session_id,
        task_id,
        status,
    );
}

fn task_evidence_history_file(entry: &AsyncTaskEntry) -> Option<PathBuf> {
    entry
        .evidence_history_file
        .clone()
        .or_else(|| {
            crate::ai::driver::runtime_ctx::try_current()
                .map(|context| context.app_proto.config.history_file.clone())
        })
        .filter(|path| !path.as_os_str().is_empty() && !entry.session_id.is_empty())
}

/// For a tracked task, attempt to persist the full result before sending it over IPC.
/// IPC failures return a visible error; a saved result remains recoverable from the parent
/// ledger. If the channel owner has exited and persistence succeeded, skip that channel
/// and leave collection to a later foreground turn.
pub(crate) fn publish_task_result(
    os: &mut dyn Kernel,
    task_id: Option<&str>,
    pid: u64,
    result_channel_id: u64,
    payload: String,
) -> Result<(), String> {
    let task = task_id.and_then(|task_id| {
        with_task_entry(task_id, |entry| entry.clone())
            .filter(|entry| entry.pid == pid && entry.result_channel_id == result_channel_id)
            .map(|entry| (task_id.to_string(), entry))
    });
    let Some((task_id, entry)) = task else {
        let channel = ChannelId(result_channel_id);
        os.channel_send(Some(pid), channel, payload)?;
        os.channel_close(None, channel)?;
        if os.channel_meta(channel).is_some_and(|metadata| {
            metadata
                .ref_holders
                .iter()
                .any(|holder| holder == "task_result.producer")
        }) {
            os.channel_release_named(channel, "task_result.producer")?;
        }
        return Ok(());
    };
    let result: StoredTaskResult = serde_json::from_str(&payload).map_err(|error| {
        format!("cannot publish task {task_id}: invalid terminal result: {error}")
    })?;
    let history_file = task_evidence_history_file(&entry)
        .filter(|path| !path.as_os_str().is_empty() && !entry.session_id.is_empty());
    let persistence = history_file.as_ref().map(|history_file| {
        let rendered = format_task_result_with_id(&task_id, &entry, result.clone());
        let report = TaskReportTask::terminal(&task_id, &entry, &result);
        crate::ai::history::record_published_task_evidence_with_report(
            history_file,
            &entry.session_id,
            crate::ai::history::DeliveredTaskEvidence {
                task_id: &task_id,
                description: &entry.description,
                agent_name: &entry.agent_name,
                model: &entry.model,
                status: &result.status,
                payload: &rendered,
            },
            Some(&report),
        )
    });
    if matches!(&persistence, Some(Ok(false))) {
        // A terminal publication already owns this slot, including one collected earlier.
        return Ok(());
    }
    let mut errors = Vec::new();
    if let Some(Err(error)) = &persistence {
        errors.push(format!("durable publication failed: {error}"));
    }
    let channel = ChannelId(result_channel_id);
    let owner_has_exited = os
        .channel_meta(channel)
        .and_then(|metadata| metadata.owner_pid)
        .is_some_and(|owner_pid| {
            !os.get_process(owner_pid)
                .is_some_and(|process| process.state != ProcessState::Terminated)
        });
    let sent = if matches!(&persistence, Some(Ok(true))) && owner_has_exited {
        false
    } else {
        match os.channel_send(Some(pid), channel, payload) {
            Ok(()) => true,
            Err(error) => {
                let error = error.trim_end_matches('.');
                let saved = matches!(&persistence, Some(Ok(true)));
                let recovery = if saved {
                    "The full result is saved in the parent ledger; task_wait/task_status can collect it."
                } else {
                    "The result could not be saved in the parent ledger; retain the child history for recovery."
                };
                let warning = format!(
                    "[Task result delivery warning] IPC publication failed: {error}. {recovery}"
                );
                if saved
                    && let Some(history_file) = &history_file
                    && let Err(error) = crate::ai::history::record_task_publication_warning(
                        history_file,
                        &entry.session_id,
                        &task_id,
                        &warning,
                    )
                {
                    errors.push(format!("failed to save IPC delivery warning: {error}"));
                }
                errors.push(warning);
                false
            }
        }
    };
    if (sent || matches!(&persistence, Some(Ok(true)))) && os.channel_meta(channel).is_some() {
        // Closing is a host lifecycle operation; the producer is not the consumer owner.
        if let Err(error) = os.channel_close(None, channel) {
            errors.push(format!("failed to close result channel: {error}"));
        }
        if let Err(error) = os.channel_release_named(channel, "task_result.producer") {
            errors.push(format!("failed to release result producer: {error}"));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("task_id={task_id}: {}", errors.join("; ")))
    }
}

/// Read persisted evidence (status + payload) for the given session and task IDs.
/// Returns None when there is no driver context or no persisted record.
pub(super) fn read_persisted_task_evidence_status(
    session_id: &str,
    task_id: &str,
) -> Result<Option<(String, String)>, String> {
    let Some(context) = crate::ai::driver::runtime_ctx::try_current() else {
        return Ok(None);
    };
    crate::ai::history::read_task_evidence_status_payload(
        context.app_proto.config.history_file.as_path(),
        session_id,
        task_id,
    )
    .map_err(|error| format!("failed to read task evidence for {task_id}: {error}"))
}

/// One terminal result drained from a subagent's result channel.
pub(super) struct DrainedTaskResult {
    pub(super) result: StoredTaskResult,
    pub(super) rendered: String,
}

/// Recover the committed prefix for retryable outcomes, followed by mail
/// that arrived after dispatch. A completed worker leaves only the live tail.
fn render_undelivered_scheduler_mailbox(
    os: &dyn Kernel,
    task_id: &str,
    entry: &AsyncTaskEntry,
    status: &str,
    history_file: Option<&std::path::Path>,
    rendered: &mut String,
    previous_start: Option<usize>,
) -> Result<Option<usize>, String> {
    if task_backend(entry.backend).execution_mode() != ExecutionMode::External {
        return Ok(previous_start);
    }
    let live = os.get_process(entry.pid).map(|process| &process.mailbox);
    if previous_start.is_some() && live.is_none_or(|mailbox| mailbox.is_empty()) {
        return Ok(previous_start);
    }

    let mut entries = if let Some(history_file) = history_file
        && is_retryable_task_status(status)
    {
        scheduler_mailbox::read_committed(history_file, &entry.session_id, task_id, entry.pid)
            .map_err(|error| {
                format!("failed to read committed scheduler mailbox for {task_id}: {error}")
            })?
    } else {
        std::collections::VecDeque::new()
    };
    entries.extend(live.into_iter().flatten().cloned());
    if entries.is_empty() {
        return Ok(previous_start);
    }
    scheduler_mailbox::render_evidence(rendered, previous_start, entry.pid, &entries).map(Some)
}

pub(super) struct ReadyTaskBatch {
    pub(super) rendered: Vec<String>,
    pub(super) finished_ids: Vec<String>,
    pub(super) pending_ids: Vec<String>,
    pub(super) collection_errors: Vec<String>,
}

/// Collect a validated wait snapshot without parking. Each task uses the normal durable
/// collection path; a later collection error must not hide results already delivered.
pub(super) fn collect_ready_task_batch(
    owner_pid: u64,
    tracked: &[(String, AsyncTaskEntry)],
) -> Result<ReadyTaskBatch, String> {
    let mut batch = ReadyTaskBatch {
        rendered: Vec::new(),
        finished_ids: Vec::new(),
        pending_ids: Vec::new(),
        collection_errors: Vec::new(),
    };
    with_os_kernel(|os| {
        if !os
            .get_process(owner_pid)
            .is_some_and(|process| process.state != ProcessState::Terminated)
        {
            return Ok(());
        }
        let outcomes = drain_task_results(
            os,
            tracked
                .iter()
                .map(|(task_id, entry)| (task_id.as_str(), entry)),
            "subagent result collected during wake-up",
            false,
        );
        for ((task_id, _), outcome) in tracked.iter().zip(outcomes) {
            match outcome {
                Ok(Some(collected)) => {
                    batch.rendered.push(collected.rendered);
                    batch.finished_ids.push(task_id.clone());
                }
                Ok(None) => batch.pending_ids.push(task_id.clone()),
                Err(error) => {
                    batch.pending_ids.push(task_id.clone());
                    batch
                        .collection_errors
                        .push(format!("task_id={task_id}: {error}"));
                }
            }
        }
        Ok(())
    })?;
    // Never hold registry -> kernel locks. Only successfully collected entries are removed;
    // failed collections keep their channel or durable payload available for a later retry.
    for task_id in &batch.finished_ids {
        remove_task_entry(task_id);
    }
    Ok(batch)
}

/// Drain a terminal result: persist evidence first, consume the channel, then release the IPC
/// resources and terminate the kernel process. Returns `Ok(None)` while the task is still running.
///
/// The registry entry is deliberately left untouched. Callers remove each successfully
/// collected entry after the kernel closure returns; failed collections keep their entries
/// available for retry.
pub(super) fn drain_task_result(
    os: &mut dyn Kernel,
    task_id: &str,
    entry: &AsyncTaskEntry,
    cleanup_reason: &str,
) -> Result<Option<DrainedTaskResult>, String> {
    drain_task_results(os, [(task_id, entry)], cleanup_reason, true)
        .pop()
        .expect("one task outcome")
        .map(|collected| {
            collected.map(|collected| DrainedTaskResult {
                result: collected.result.expect("full single task result retained"),
                rendered: collected.rendered,
            })
        })
}

struct PreparedTaskCollection {
    result: Option<StoredTaskResult>,
    status: String,
    rendered: String,
    report: TaskReportTask,
    history_file: Option<PathBuf>,
    scheduler_mailbox_start: Option<usize>,
    persist: bool,
    consume: bool,
}

enum PreparedTaskOutcome {
    Pending {
        report: TaskReportTask,
        observation_error: Option<String>,
    },
    Ready(PreparedTaskCollection),
}

impl PreparedTaskOutcome {
    fn as_ready(&self) -> Option<&PreparedTaskCollection> {
        match self {
            Self::Ready(prepared) => Some(prepared),
            Self::Pending { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TaskCollectionStage {
    BeforePrepare,
    Pending,
}

pub(super) struct CollectedTaskResult {
    pub(super) result: Option<StoredTaskResult>,
    pub(super) status: String,
    pub(super) rendered: String,
}

pub(super) fn collection_error_with_results(mut error: String, rendered: &[String]) -> String {
    if !rendered.is_empty() {
        error.push_str("\n\n[Task results collected before the error]\n");
        error.push_str(&rendered.join("\n\n---\n\n"));
    }
    error
}

/// Stage results without consuming IPC, save each storage/session group once, and
/// only then finalize successful rows. Render-only callers do not retain raw results.
pub(super) fn drain_task_results<'a>(
    os: &mut dyn Kernel,
    tracked: impl IntoIterator<Item = (&'a str, &'a AsyncTaskEntry)>,
    cleanup_reason: &str,
    retain_result: bool,
) -> Vec<Result<Option<CollectedTaskResult>, String>> {
    drain_task_results_with_observer(os, tracked, cleanup_reason, retain_result, |_, _, _, _| {
        Ok(())
    })
}

/// Observe each task within its dependency wave, before later-wave cleanup.
pub(super) fn drain_task_results_with_observer<'a>(
    os: &mut dyn Kernel,
    tracked: impl IntoIterator<Item = (&'a str, &'a AsyncTaskEntry)>,
    cleanup_reason: &str,
    retain_result: bool,
    mut observer: impl FnMut(
        &mut dyn Kernel,
        &str,
        &AsyncTaskEntry,
        TaskCollectionStage,
    ) -> Result<(), String>,
) -> Vec<Result<Option<CollectedTaskResult>, String>> {
    let tracked = tracked.into_iter().collect::<Vec<_>>();
    let mut outcomes = Vec::with_capacity(tracked.len());
    let mut start = 0;
    while start < tracked.len() {
        // A prior cleanup can change a duplicate's channel or a descendant's state.
        // Preserve sequential sampling for those accepted snapshots using ordered waves.
        let end = start + independent_task_wave_len(os, &tracked[start..]);
        outcomes.extend(drain_task_result_wave(
            os,
            &tracked[start..end],
            cleanup_reason,
            retain_result,
            &mut observer,
        ));
        start = end;
    }
    outcomes
}

fn independent_task_wave_len(os: &dyn Kernel, tracked: &[(&str, &AsyncTaskEntry)]) -> usize {
    if tracked.len() < 2 {
        return tracked.len();
    }
    let (first_id, first) = tracked[0];
    let Some(first_parents) = task_ancestor_chain(os, first.pid) else {
        return 1;
    };
    let mut ids = FastSet::default();
    let mut pids = FastSet::default();
    let mut owners = FastSet::default();
    let mut channels = FastSet::default();
    let mut futexes = FastSet::default();
    let mut ancestors = FastSet::default();
    ids.insert(first_id);
    pids.insert(first.pid);
    owners.insert(first.owner_pid);
    channels.insert(first.result_channel_id);
    futexes.insert(first.completion_futex_addr);
    ancestors.extend(first_parents);
    let mut len = 1;
    for &(task_id, entry) in &tracked[1..] {
        if ids.contains(task_id)
            || pids.contains(&entry.pid)
            || owners.contains(&entry.pid)
            || pids.contains(&entry.owner_pid)
            || channels.contains(&entry.result_channel_id)
            || futexes.contains(&entry.completion_futex_addr)
            || ancestors.contains(&entry.pid)
        {
            break;
        }
        let Some(parents) = task_ancestor_chain(os, entry.pid) else {
            break;
        };
        if parents.iter().any(|parent| pids.contains(parent)) {
            break;
        }
        ids.insert(task_id);
        pids.insert(entry.pid);
        owners.insert(entry.owner_pid);
        channels.insert(entry.result_channel_id);
        futexes.insert(entry.completion_futex_addr);
        ancestors.extend(parents);
        len += 1;
    }
    len
}

fn task_ancestor_chain(os: &dyn Kernel, mut pid: u64) -> Option<Vec<u64>> {
    let mut parents = Vec::new();
    let mut visited = FastSet::default();
    while visited.insert(pid) {
        let Some(parent) = os.get_process(pid).and_then(|process| process.parent_pid) else {
            return Some(parents);
        };
        parents.push(parent);
        pid = parent;
    }
    // A malformed ancestry cannot establish independent cleanup.
    None
}

fn drain_task_result_wave(
    os: &mut dyn Kernel,
    tracked: &[(&str, &AsyncTaskEntry)],
    cleanup_reason: &str,
    retain_result: bool,
    observer: &mut impl FnMut(
        &mut dyn Kernel,
        &str,
        &AsyncTaskEntry,
        TaskCollectionStage,
    ) -> Result<(), String>,
) -> Vec<Result<Option<CollectedTaskResult>, String>> {
    let mut staged = tracked
        .iter()
        .map(|(task_id, entry)| {
            observer(os, task_id, entry, TaskCollectionStage::BeforePrepare)?;
            let mut prepared = prepare_task_collection(os, task_id, entry, retain_result)?;
            if let PreparedTaskOutcome::Pending {
                observation_error, ..
            } = &mut prepared
            {
                *observation_error =
                    observer(os, task_id, entry, TaskCollectionStage::Pending).err();
            }
            Ok(prepared)
        })
        .collect::<Vec<_>>();
    let mut groups = FastMap::<(PathBuf, String), Vec<usize>>::default();
    for (index, ((_, entry), prepared)) in tracked.iter().zip(&staged).enumerate() {
        if let Ok(PreparedTaskOutcome::Ready(prepared)) = prepared
            && prepared.persist
            && let Some(history_file) = &prepared.history_file
        {
            groups
                .entry((history_file.clone(), entry.session_id.clone()))
                .or_default()
                .push(index);
        }
    }
    for ((history_file, session_id), indices) in groups {
        let rows = indices
            .iter()
            .map(|&index| {
                let (task_id, entry) = tracked[index];
                let prepared = staged[index].as_ref().unwrap().as_ready().unwrap();
                crate::ai::history::TaskCollection {
                    evidence: crate::ai::history::DeliveredTaskEvidence {
                        task_id,
                        description: &entry.description,
                        agent_name: &entry.agent_name,
                        model: &entry.model,
                        status: &prepared.status,
                        payload: &prepared.rendered,
                    },
                    report: Some(&prepared.report),
                    scheduler_mailbox_start: prepared.scheduler_mailbox_start,
                }
            })
            .collect::<Vec<_>>();
        let saved =
            crate::ai::history::record_task_collection_batch(&history_file, &session_id, &rows);
        drop(rows);
        match saved {
            Ok(saved) => {
                for (index, outcome) in indices.into_iter().zip(saved) {
                    if let Err(error) = outcome {
                        staged[index] = Err(format!(
                            "failed to persist task evidence for {}: {error}",
                            tracked[index].0
                        ));
                    }
                }
            }
            Err(error) => {
                for index in indices {
                    staged[index] = Err(format!(
                        "failed to persist task evidence for {}: {error}",
                        tracked[index].0
                    ));
                }
            }
        }
    }
    // All group checkpoints have completed before any IPC consume or cleanup.
    tracked
        .iter()
        .zip(staged)
        .map(|((task_id, entry), prepared)| match prepared? {
            PreparedTaskOutcome::Pending {
                report,
                observation_error,
            } => {
                record_report_task(report);
                observation_error.map_or(Ok(None), Err)
            }
            PreparedTaskOutcome::Ready(prepared) => {
                record_report_task(prepared.report);
                if prepared.consume
                    && read_task_result(os, entry.result_channel_id, true)?.is_none()
                {
                    return Err(format!(
                        "task result for {task_id} disappeared after durable persistence"
                    ));
                }
                mark_task_retry_status(task_id, &prepared.status);
                lock_unpoisoned(&TASK_PROGRESS_REGISTRY).take(&task_id.to_string());
                cleanup_collected_task(os, entry, cleanup_reason);
                Ok(Some(CollectedTaskResult {
                    result: prepared.result,
                    status: prepared.status,
                    rendered: prepared.rendered,
                }))
            }
        })
        .collect()
}

fn prepare_task_collection(
    os: &mut dyn Kernel,
    task_id: &str,
    entry: &AsyncTaskEntry,
    retain_result: bool,
) -> Result<PreparedTaskOutcome, String> {
    let history_file = task_evidence_history_file(entry);
    let read_saved_report = |history_file: &std::path::Path| {
        crate::ai::history::read_task_collection_report(history_file, &entry.session_id, task_id)
            .map_err(|error| {
                format!("failed to read structured task evidence for {task_id}: {error}")
            })
    };
    let Some(result) = read_task_result(os, entry.result_channel_id, false)? else {
        if let Some(history_file) = history_file.as_deref()
            && let Some((status, mut rendered, delivered)) =
                crate::ai::history::read_available_task_evidence_status_payload(
                    history_file,
                    &entry.session_id,
                    task_id,
                )
                .map_err(|error| {
                    format!("failed to read available task evidence for {task_id}: {error}")
                })?
        {
            // A missing report falls back to entry-derived metadata; read errors
            // propagate so collection can be retried.
            let (report, previous_mailbox_start) =
                read_saved_report(history_file)?.unwrap_or_else(|| {
                    (
                        TaskReportTask {
                            active: false,
                            output: Some(rendered.clone()),
                            ..TaskReportTask::from_entry(task_id, entry, status.clone(), false)
                        },
                        None,
                    )
                });
            // Durable terminal truth takes precedence over an AIOS process that has not been
            // torn down yet, including a collection interrupted after its ledger commit.
            let mailbox_start = render_undelivered_scheduler_mailbox(
                os,
                task_id,
                entry,
                &status,
                Some(history_file),
                &mut rendered,
                previous_mailbox_start,
            )?;
            let result = retain_result.then(|| StoredTaskResult {
                status: status.clone(),
                output: rendered.clone(),
                error: None,
                cancel_reason: report.cancel_reason.clone(),
                partial_output: report.partial_output.clone(),
                progress: None,
                backend_session: None,
                verification: report.verification.clone(),
            });
            return Ok(PreparedTaskOutcome::Ready(PreparedTaskCollection {
                result,
                status,
                rendered,
                report,
                history_file: Some(history_file.to_path_buf()),
                scheduler_mailbox_start: mailbox_start,
                persist: !delivered || mailbox_start.is_some(),
                consume: false,
            }));
        }
        if is_task_pending(os, entry.pid)? {
            let (status, active) = task_state_snapshot(os, entry.result_channel_id, entry.pid)?;
            return Ok(PreparedTaskOutcome::Pending {
                report: TaskReportTask::from_entry(task_id, entry, status, active),
                observation_error: None,
            });
        }
        let result = StoredTaskResult {
            status: TaskTerminalStatus::Failed.as_str().to_string(),
            output: String::new(),
            error: Some(format!(
                "Subagent process pid={} terminated without publishing any output.",
                entry.pid
            )),
            cancel_reason: None,
            partial_output: None,
            progress: current_task_progress(task_id),
            backend_session: backend_session::record_session(
                task_backend(entry.backend).descriptor().id,
                task_id,
                None,
            ),
            verification: None,
        };
        let mut rendered = format_task_result_with_id(task_id, entry, result.clone());
        let mailbox_start = render_undelivered_scheduler_mailbox(
            os,
            task_id,
            entry,
            &result.status,
            history_file.as_deref(),
            &mut rendered,
            None,
        )?;
        let report = TaskReportTask::terminal(task_id, entry, &result);
        return Ok(PreparedTaskOutcome::Ready(PreparedTaskCollection {
            status: result.status.clone(),
            result: retain_result.then_some(result),
            rendered,
            report,
            history_file,
            scheduler_mailbox_start: mailbox_start,
            persist: true,
            consume: false,
        }));
    };

    // A checkpoint failure can leave the channel intact after the ledger committed.
    let (mut rendered, saved_report) = if let Some(history_file) = history_file.as_deref()
        && let Some((_, rendered)) = crate::ai::history::read_task_evidence_status_payload(
            history_file,
            &entry.session_id,
            task_id,
        )
        .map_err(|error| format!("failed to read delivered task evidence for {task_id}: {error}"))?
    {
        (rendered, read_saved_report(history_file)?)
    } else {
        (
            format_task_result_with_id(task_id, entry, result.clone()),
            None,
        )
    };
    let (report, previous_mailbox_start) =
        saved_report.unwrap_or_else(|| (TaskReportTask::terminal(task_id, entry, &result), None));
    let mailbox_start = render_undelivered_scheduler_mailbox(
        os,
        task_id,
        entry,
        &result.status,
        history_file.as_deref(),
        &mut rendered,
        previous_mailbox_start,
    )?;
    Ok(PreparedTaskOutcome::Ready(PreparedTaskCollection {
        status: result.status.clone(),
        result: retain_result.then_some(result),
        rendered,
        report,
        history_file,
        scheduler_mailbox_start: mailbox_start,
        persist: true,
        consume: true,
    }))
}

pub(super) enum OwnedTaskPoll {
    Pending {
        state: String,
    },
    Terminal {
        result: StoredTaskResult,
        rendered: String,
    },
}

/// Non-blocking collection entry point used by the Team/Graph orchestrator.
///
/// Follows the same truth path as `task_status`: persist evidence first, then
/// consume the channel, and finally clean up IPC and the registry. This way the
/// graph executor does not build a second subagent result protocol and cannot
/// bypass the durable evidence that context rebuild depends on.
pub(super) fn poll_owned_task_result(task_id: &str) -> Result<OwnedTaskPoll, String> {
    poll_owned_task_results([task_id])
        .pop()
        .expect("one owned task outcome")
}

/// Poll independent tasks together, retaining input order and per-task errors.
pub(super) fn poll_owned_task_results<'a>(
    task_ids: impl IntoIterator<Item = &'a str>,
) -> Vec<Result<OwnedTaskPoll, String>> {
    let task_ids = task_ids.into_iter().collect::<Vec<_>>();
    let mut outcomes = Vec::with_capacity(task_ids.len());
    let mut start = 0;
    while start < task_ids.len() {
        let mut seen = FastSet::default();
        let mut end = start;
        while end < task_ids.len() && seen.insert(task_ids[end]) {
            end += 1;
        }
        // A repeated id must observe registry removal from its previous poll.
        outcomes.extend(poll_owned_task_batch(&task_ids[start..end]));
        start = end;
    }
    outcomes
}

fn poll_owned_task_batch(task_ids: &[&str]) -> Vec<Result<OwnedTaskPoll, String>> {
    let current_session_id = crate::ai::driver::runtime_ctx::current_session_id_or_empty();
    let current_owner_pid = match current_task_owner_pid() {
        Ok(owner) => owner,
        Err(error) => return task_ids.iter().map(|_| Err(error.clone())).collect(),
    };
    let entries = {
        let registry = lock_task_registry();
        task_ids
            .iter()
            .map(|task_id| registry.get_ref(&task_id.to_string()).cloned())
            .collect::<Vec<_>>()
    };
    let mut outcomes = task_ids.iter().map(|_| None).collect::<Vec<_>>();
    let mut tracked = Vec::new();
    for (index, (&task_id, entry)) in task_ids.iter().zip(entries).enumerate() {
        let Some(entry) = entry else {
            // A prior collection can remove the registry entry before the
            // graph checkpoint is saved; durable terminal evidence is replayable.
            outcomes[index] = Some(
                read_persisted_task_evidence_status(&current_session_id, task_id).and_then(
                    |saved| match saved {
                        Some((status, payload)) => Ok(OwnedTaskPoll::Terminal {
                            result: StoredTaskResult {
                                status,
                                output: payload.clone(),
                                error: None,
                                cancel_reason: None,
                                partial_output: None,
                                progress: None,
                                backend_session: None,
                                verification: None,
                            },
                            rendered: payload,
                        }),
                        None => Err(format!("Unknown graph-managed task_id: {task_id}")),
                    },
                ),
            );
            continue;
        };
        if !task_entry_owned_by(&entry, &current_session_id, current_owner_pid) {
            outcomes[index] = Some(Err(format!(
                "Task {task_id} is not owned by the current process/session"
            )));
            continue;
        }
        tracked.push((index, task_id, entry));
    }
    if !tracked.is_empty() {
        let polls = with_os_kernel(|os| {
            let mut pending_states = Vec::new();
            let collected = drain_task_results_with_observer(
                os,
                tracked.iter().map(|(_, task_id, entry)| (*task_id, entry)),
                "subagent result collected by agent graph",
                true,
                |os, _, entry, stage| {
                    if stage == TaskCollectionStage::Pending {
                        pending_states.push(task_state_string(
                            os,
                            entry.result_channel_id,
                            entry.pid,
                        )?);
                    }
                    Ok(())
                },
            );
            let mut pending_states = pending_states.into_iter();
            Ok(collected
                .into_iter()
                .map(|collected| {
                    collected.and_then(|collected| match collected {
                        Some(collected) => Ok(OwnedTaskPoll::Terminal {
                            result: collected.result.expect("full owned task result retained"),
                            rendered: collected.rendered,
                        }),
                        None => Ok(OwnedTaskPoll::Pending {
                            state: pending_states
                                .next()
                                .expect("every pending task was observed"),
                        }),
                    })
                })
                .collect::<Vec<_>>())
        });
        let polls = match polls {
            Ok(polls) => polls,
            Err(error) => tracked.iter().map(|_| Err(error.clone())).collect(),
        };
        for ((index, task_id, _), poll) in tracked.into_iter().zip(polls) {
            if matches!(&poll, Ok(OwnedTaskPoll::Terminal { .. })) {
                remove_task_entry(task_id);
            }
            outcomes[index] = Some(poll);
        }
    }
    outcomes
        .into_iter()
        .map(|outcome| outcome.expect("every owned task has an outcome"))
        .collect()
}

/// After collecting a terminal result, release all IPC and terminate and reap
/// the corresponding kernel process.
///
/// The result payload may wake the parent agent before the driver finishes
/// updating the final process state; therefore the collector cannot rely on
/// `drop_terminated` alone. Whether the process is still Ready/Running or
/// already Terminated, terminal collection closes out the one-shot subagent
/// task so the process table does not grow indefinitely.
pub(super) fn cleanup_collected_task(os: &mut dyn Kernel, entry: &AsyncTaskEntry, reason: &str) {
    let channel_id = ChannelId(entry.result_channel_id);
    let _ = os.channel_close(None, channel_id);
    let _ = os.channel_release_named(channel_id, "task_result.consumer");
    let _ = os.channel_release_named(channel_id, "task_result.producer");
    let _ = os.channel_destroy(None, channel_id);
    let _ = os.futex_destroy(entry.completion_futex_addr);

    if os.get_process(entry.pid).is_none() {
        return;
    }

    // Defend against tests or a corrupted registry registering the foreground
    // owner itself as a task pid; collecting a subagent result must never
    // terminate a still-running parent process. If it has already terminated,
    // the cleanup below still runs normally and drops it.
    if entry.pid == entry.owner_pid
        && !matches!(
            os.get_process(entry.pid).map(|process| &process.state),
            Some(ProcessState::Terminated)
        )
    {
        return;
    }

    // kill_process uses the current pid for parent/child permission checks. The
    // normal path keeps the owner as current; when the session owner is gone we
    // fall back to the child terminating itself, so deleting a session never
    // leaves an orphan behind.
    let collector_pid = if os.get_process(entry.owner_pid).is_some() {
        entry.owner_pid
    } else {
        entry.pid
    };
    os.set_current_pid(Some(collector_pid));
    let _ = os.cleanup_process_resources(entry.pid);
    if !matches!(
        os.get_process(entry.pid).map(|process| &process.state),
        Some(ProcessState::Terminated)
    ) {
        let _ = os.kill_process(entry.pid, reason.to_string());
    }
    let _ = os.drop_terminated(entry.pid);

    if entry.owner_pid != entry.pid && os.get_process(entry.owner_pid).is_some() {
        os.set_current_pid(Some(entry.owner_pid));
    } else {
        os.set_current_pid(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext, TURN_IDENTITY};
    use crate::ai::history::{
        SessionStore, read_task_evidence_report, read_task_evidence_status_payload,
    };
    use serde_json::json;

    #[test]
    fn scheduler_mailbox_delivery_retry_is_idempotent_after_checkpoint_failure() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut observations = Vec::new();
        for (status, has_channel) in [("completed", true), ("failed", false), ("cancelled", false)]
        {
            let mut app = super::super::tests::test_app_with_model("fixture-model".into());
            let id = uuid::Uuid::new_v4().simple().to_string();
            let root = std::env::temp_dir().join(format!("mailbox-retry-{id}"));
            app.config.history_file = root.join("history.sqlite");
            app.session_history_file = app.config.history_file.clone();
            app.session_id = format!("mailbox-retry-{id}");
            let task_id = format!("task-{id}");
            let checkpoint = SessionStore::new(&app.config.history_file)
                .session_assets_dir(&app.session_id)
                .join("context-checkpoints/task-evidence.md");
            let (owner, pid, channel, futex) = {
                let mut os = app.os.lock().unwrap();
                let owner =
                    os.begin_foreground("parent".into(), "collect evidence".into(), 10, 8, None);
                let pid = os
                    .spawn(
                        Some(owner),
                        "external".into(),
                        "task".into(),
                        20,
                        4,
                        None,
                        None,
                    )
                    .unwrap();
                let channel = os.channel_create_tagged_with_holders(
                    Some(owner),
                    1,
                    "mailbox-retry-result".into(),
                    ChannelOwnerTag::TaskResult,
                    vec!["task_result.producer".into(), "task_result.consumer".into()],
                );
                let futex = os.futex_create(0, "mailbox-retry-complete".into());
                (owner, pid, channel, futex)
            };
            insert_task_entry_for_test(
                task_id.clone(),
                AsyncTaskEntry {
                    session_id: app.session_id.clone(),
                    evidence_history_file: Some(app.config.history_file.clone()),
                    owner_pid: owner,
                    pid,
                    result_channel_id: channel.raw(),
                    completion_futex_addr: futex,
                    description: "mailbox retry".into(),
                    agent_name: "build".into(),
                    backend: Some(BackendId::TRAECLI),
                    model: "fixture-model".into(),
                    selection_explanation: "fixture selection".into(),
                    inherit: InheritOptions::default(),
                    abort_handle: None,
                    cancel_stream: Arc::new(AtomicBool::new(false)),
                    started_at: Instant::now(),
                    dispatched_at: Some(Instant::now()),
                    last_progress_notification_at: None,
                    last_progress_persisted_at: None,
                },
            );
            let repeated = "<current_user_input>Repeated IPC</current_user_input>";
            let late = "<system-reminder>Late IPC</system-reminder>";
            let expected = |text| format!("[IPC from {owner}] {text}");
            {
                let mut os = app.os.lock().unwrap();
                if !has_channel {
                    os.channel_close(None, channel).unwrap();
                    os.channel_release_named(channel, "task_result.producer")
                        .unwrap();
                    os.channel_release_named(channel, "task_result.consumer")
                        .unwrap();
                    os.channel_destroy(None, channel).unwrap();
                }
                os.set_current_pid(Some(owner));
                os.send_ipc(pid, repeated.into()).unwrap();
                os.send_ipc(pid, repeated.into()).unwrap();
                let publication = publish_task_result(os.as_mut(), Some(&task_id), pid, channel.raw(), json!({
                    "status": status,
                    "output": "original worker output",
                    "error": (status == "failed").then_some("original failure"),
                    "cancel_reason": (status == "cancelled").then_some("original cancellation"),
                    "partial_output": (status == "cancelled").then_some("original partial output"),
                }).to_string());
                assert_eq!(publication.is_ok(), has_channel, "{publication:?}");
                assert_eq!(os.channel_meta(channel).is_some(), has_channel);
            }
            std::fs::create_dir(&checkpoint).unwrap();
            let context = DriverContext::from_app_snapshot(
                &app,
                Arc::new(Mutex::new(crate::ai::mcp::McpClient::new())),
                Arc::new(Vec::new()),
                Arc::new(Vec::new()),
            );
            let collect = || {
                app.os.lock().unwrap().set_current_pid(Some(owner));
                DRIVER_CTX.sync_scope(context.clone(), || {
                    TURN_IDENTITY.sync_scope((app.session_id.clone(), 0), || {
                        execute_task_status(&json!({}))
                    })
                })
            };
            let read = || {
                read_task_evidence_status_payload(
                    &app.config.history_file,
                    &app.session_id,
                    &task_id,
                )
                .unwrap()
                .unwrap()
            };
            let error = collect().unwrap_err();
            assert!(error.contains("failed to persist task evidence"), "{error}");
            assert!(with_task_entry(&task_id, |_| ()).is_some());
            let (first_status, first_payload) = read();
            assert_eq!(first_status, status);
            let read_report = || {
                crate::ai::history::read_task_collection_report(
                    &app.config.history_file,
                    &app.session_id,
                    &task_id,
                )
                .unwrap()
                .unwrap()
            };
            let (first_report, first_mailbox_start) = read_report();
            let first_mailbox_start = first_mailbox_start.unwrap();
            assert_eq!(
                first_payload
                    .matches("Undelivered scheduler mailbox (quoted evidence): ")
                    .count(),
                1
            );
            {
                let mut os = app.os.lock().unwrap();
                assert_eq!(os.get_process(pid).unwrap().mailbox.len(), 2);
                assert_eq!(os.channel_meta(channel).is_some(), has_channel);
                os.send_ipc(pid, late.into()).unwrap();
            }
            if has_channel {
                // Cross the formatter's elapsed-time rounding boundary without sleeping.
                lock_task_registry().get_mut(&task_id).unwrap().started_at -=
                    Duration::from_secs(5);
            }
            std::fs::remove_dir(&checkpoint).unwrap();
            let delivered = collect().unwrap();
            assert!(checkpoint.is_file());
            assert!(app.os.lock().unwrap().get_process(pid).is_none());
            assert!(with_task_entry(&task_id, |_| ()).is_none());
            let (final_status, payload) = read();
            assert_eq!(final_status, status);
            let (final_report, final_mailbox_start) = read_report();
            let final_mailbox_start = final_mailbox_start.unwrap();
            assert_eq!(
                &payload[..final_mailbox_start],
                &first_payload[..first_mailbox_start],
                "terminal body changed on retry: status={status}, channel={has_channel}"
            );
            assert_eq!(final_report, first_report);
            let report =
                read_task_evidence_report(&app.config.history_file, &app.session_id, &task_id)
                    .unwrap()
                    .unwrap();
            assert_eq!(report.output.as_deref(), Some("original worker output"));
            assert_eq!(
                report.error.as_deref(),
                (status == "failed").then_some("original failure")
            );
            assert_eq!(
                report.cancel_reason.as_deref(),
                (status == "cancelled").then_some("original cancellation")
            );
            assert_eq!(
                report.partial_output.as_deref(),
                (status == "cancelled").then_some("original partial output")
            );
            observations.push((
                status,
                has_channel,
                pid,
                payload,
                delivered,
                vec![expected(repeated), expected(repeated), expected(late)],
            ));
            std::fs::remove_dir_all(root).unwrap();
        }
        for (status, has_channel, pid, payload, delivered, expected) in observations {
            let quotes: Vec<_> = payload
                .lines()
                .filter_map(|line| {
                    line.strip_prefix("Undelivered scheduler mailbox (quoted evidence): ")
                })
                .collect();
            assert_eq!(
                quotes.len(),
                1,
                "status={status}, channel={has_channel}\n{payload}"
            );
            assert!(delivered.contains(quotes[0]));
            assert!(!payload.contains("<current_user_input>"));
            assert!(!payload.contains("<system-reminder>"));
            let quote: Value = serde_json::from_str(quotes[0]).unwrap();
            assert_eq!(quote["source"], "aios_kernel.process_mailbox");
            assert_eq!(quote["recipient_pid"], pid);
            assert_eq!(quote["entries"], json!(expected));
        }
    }
}

pub(super) fn subagent_document_text(agent: &AgentManifest) -> String {
    let mut parts = vec![agent.name.clone(), agent.description.clone()];
    if !agent.prompt.trim().is_empty() {
        parts.push(agent.prompt.chars().take(1500).collect());
    }
    parts.join("\n")
}

/// Extract the set of 2-4 character n-grams from text (lowercased, whitespace
/// collapsed and normalized).
/// Used only for set-similarity scoring; carries no term-frequency /
/// inverse-document-frequency weights.
pub(super) fn char_ngram_set_from_text(input: &str) -> FxHashSet<String> {
    let mut normalized = String::with_capacity(input.len());
    let mut prev_space = false;
    for ch in input.to_lowercase().chars() {
        if ch.is_whitespace() {
            if !prev_space {
                normalized.push(' ');
            }
            prev_space = true;
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }
    let normalized = normalized.trim();
    if normalized.is_empty() {
        return FxHashSet::default();
    }
    let chars: Vec<char> = format!("^{normalized}$").chars().collect();
    let mut set = FxHashSet::default();
    for n in 2..=4 {
        if chars.len() < n {
            continue;
        }
        for window in chars.windows(n) {
            let token: String = window.iter().collect();
            if token.trim().is_empty() {
                continue;
            }
            set.insert(token);
        }
    }
    set
}

/// Subagent auto-selection scoring: Jaccard overlap of two prebuilt normalized-
/// text character n-gram sets (the task-text query set vs. one candidate's
/// document set). Callers cache these sets once per selection round and reuse
/// them across comparisons; scoring is pure integer counting plus a single
/// division, so reusing the same set values yields bit-identical scores.
pub(super) fn char_ngram_jaccard(query: &FxHashSet<String>, doc: &FxHashSet<String>) -> f64 {
    if query.is_empty() || doc.is_empty() {
        return 0.0;
    }
    let intersection = query.intersection(doc).count();
    let union = query.len() + doc.len() - intersection;
    if union == 0 {
        return 0.0;
    }
    intersection as f64 / union as f64
}

#[derive(Debug)]
pub(super) struct SelectedSubagent<'a> {
    pub(super) agent: &'a AgentManifest,
    pub(super) auto_selected: bool,
    pub(super) score: i32,
}

/// An explicit agent wins. Otherwise inherit the parent's agent type, subject to
/// the same availability and auto-selection restrictions as any other candidate.
/// An ineligible parent requires an explicit choice; only a missing parent identity
/// falls back to lexical selection, so delegation cannot silently change agent type.
pub(super) fn select_subagent_for_parent<'a>(
    all_agents: &'a [AgentManifest],
    requested_agent: Option<&str>,
    parent_agent: Option<&str>,
    description: &str,
    prompt: &str,
) -> Result<SelectedSubagent<'a>, String> {
    if requested_agent.is_some() {
        return select_subagent(all_agents, requested_agent, description, prompt);
    }
    let Some(parent_name) = parent_agent.map(str::trim).filter(|name| !name.is_empty()) else {
        return select_subagent(all_agents, None, description, prompt);
    };
    let agent = all_agents
        .iter()
        .find(|agent| agent.name.eq_ignore_ascii_case(parent_name))
        .ok_or_else(|| {
            format!(
                "Cannot auto-select parent agent '{parent_name}': it is unavailable. \
                 Specify an available subagent explicitly in the agent field."
            )
        })?;
    let ineligible_reason = if agent.disabled {
        Some("it is disabled")
    } else if agent.hidden {
        Some("it is hidden")
    } else if !agent.is_subagent() {
        Some("it is not a subagent")
    } else if !agent.auto_select {
        Some("it sets auto_select: false")
    } else {
        None
    };
    if let Some(reason) = ineligible_reason {
        return Err(format!(
            "Cannot auto-select parent agent '{}': {reason}. \
             Specify an available subagent explicitly in the agent field.",
            agent.name
        ));
    }
    Ok(SelectedSubagent {
        agent,
        auto_selected: true,
        score: 0,
    })
}

/// Select an explicit subagent or score candidates when no parent identity is
/// available. Candidates with `auto_select: false` never compete on similarity.
pub(super) fn select_subagent<'a>(
    all_agents: &'a [AgentManifest],
    requested_agent: Option<&str>,
    description: &str,
    prompt: &str,
) -> Result<SelectedSubagent<'a>, String> {
    let subagents = agents::get_subagents(all_agents);
    if subagents.is_empty() {
        return Err(
            "No subagents are available. Add at least one agent with mode: subagent or all."
                .to_string(),
        );
    }

    if let Some(requested) = requested_agent {
        if let Some(agent) = subagents
            .iter()
            .copied()
            .find(|agent| agent.name.eq_ignore_ascii_case(requested))
        {
            return Ok(SelectedSubagent {
                agent,
                auto_selected: false,
                score: 0,
            });
        }

        if let Some(agent) = agents::find_agent_by_name(all_agents, requested) {
            return Err(format!(
                "Agent '{}' exists but is not a subagent. Use a subagent or omit the agent field for auto-selection.",
                agent.name
            ));
        }

        let available = subagents
            .iter()
            .map(|agent| agent.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "Unknown subagent '{}'. Available subagents: {}",
            requested, available
        ));
    }

    // Agents with constrained output or responsibilities can opt out of lexical
    // selection while remaining available through an explicit `agent` name.
    let subagents: Vec<&AgentManifest> = subagents
        .into_iter()
        .filter(|agent| agent.auto_select)
        .collect();
    if subagents.is_empty() {
        return Err(
            "No subagent accepts auto-selection: every subagent sets auto_select: false. \
             Name one in the agent field, or mark one agent auto_select: true."
                .to_string(),
        );
    }

    let task_text = format!("{description}\n{prompt}");

    // Cache n-gram sets because each candidate participates in multiple comparisons.
    let query_ngrams = char_ngram_set_from_text(&task_text);
    let doc_ngrams: Vec<FxHashSet<String>> = subagents
        .iter()
        .map(|agent| char_ngram_set_from_text(&subagent_document_text(agent)))
        .collect();

    subagents
        .into_iter()
        .enumerate()
        .max_by(|(index_a, agent_a), (index_b, agent_b)| {
            char_ngram_jaccard(&query_ngrams, &doc_ngrams[*index_a])
                .total_cmp(&char_ngram_jaccard(&query_ngrams, &doc_ngrams[*index_b]))
                .then_with(|| agent_b.name.cmp(&agent_a.name))
        })
        .map(|(index, agent)| {
            let score = char_ngram_jaccard(&query_ngrams, &doc_ngrams[index]);
            SelectedSubagent {
                agent,
                auto_selected: true,
                score: (score * 100.0) as i32,
            }
        })
        .ok_or_else(|| "No subagents are available.".to_string())
}

pub(super) fn format_agent_model_tier(agent: &AgentManifest) -> &'static str {
    match agent.model_tier {
        Some(AgentModelTier::Light) => "light",
        Some(AgentModelTier::Standard) | None => "standard",
        Some(AgentModelTier::Heavy) => "heavy",
    }
}

pub(super) fn format_quality_tier(tier: crate::ai::provider::ModelQualityTier) -> &'static str {
    match tier {
        crate::ai::provider::ModelQualityTier::Basic => "basic",
        crate::ai::provider::ModelQualityTier::Standard => "standard",
        crate::ai::provider::ModelQualityTier::Strong => "strong",
        crate::ai::provider::ModelQualityTier::Flagship => "flagship",
    }
}

#[cfg(test)]
pub(super) fn build_selection_explanation(
    selected: &SelectedSubagent<'_>,
    selected_model: &str,
    model_override: Option<&str>,
    inherited_parent_model: bool,
) -> String {
    build_selection_explanation_for_parent(
        selected,
        selected_model,
        model_override,
        inherited_parent_model,
        None,
    )
}

pub(super) fn build_selection_explanation_for_parent(
    selected: &SelectedSubagent<'_>,
    selected_model: &str,
    model_override: Option<&str>,
    inherited_parent_model: bool,
    parent_agent: Option<&str>,
) -> String {
    let agent_reason = if selected.auto_selected {
        match parent_agent.map(str::trim).filter(|name| !name.is_empty()) {
            Some(parent) => format!("agent_reason=inherited parent agent type '{parent}'"),
            None => format!(
                "agent_reason=auto-selected as the best available subagent (parent agent unavailable; score={})",
                selected.score
            ),
        }
    } else {
        "agent_reason=explicit agent override".to_string()
    };

    let model_reason = if model_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .is_some()
    {
        "model_reason=explicit model override".to_string()
    } else if inherited_parent_model {
        "model_reason=inherited parent agent current model".to_string()
    } else {
        format!(
            "model_reason=auto-selected for agent_tier={} using {} platform via {} adapter and {} quality_tier",
            format_agent_model_tier(selected.agent),
            models::model_platform_label(selected_model),
            crate::ai::model_names::adapter_slug(models::model_adapter(selected_model)),
            format_quality_tier(models::model_quality_tier(selected_model))
        )
    };

    format!("{agent_reason}\n{model_reason}")
}

#[cfg(test)]
mod parent_selection_tests {
    use super::*;

    const DESCRIPTION: &str = "Quick fix with minimal reasoning";
    const PROMPT: &str = "Quick fix with minimal reasoning and fast execution.";

    fn manifests() -> Vec<AgentManifest> {
        serde_json::from_value(serde_json::json!([
            {"name": "build", "description": "Default agent for all tasks", "mode": "all"},
            {"name": "sharp", "description": DESCRIPTION, "prompt": PROMPT, "mode": "all"},
            {"name": "audit", "description": "Contract-bound reviewer", "mode": "all", "auto_select": false}
        ]))
        .unwrap()
    }

    #[test]
    fn auto_selection_inherits_build_despite_sharp_matching_the_task_better() {
        let all_agents = manifests();
        let scored = select_subagent(&all_agents, None, DESCRIPTION, PROMPT).unwrap();
        assert_eq!(scored.agent.name, "sharp");

        let selected =
            select_subagent_for_parent(&all_agents, None, Some("build"), DESCRIPTION, PROMPT)
                .unwrap();
        assert_eq!(selected.agent.name, "build");
        assert!(selected.auto_selected);
        let explanation = build_selection_explanation_for_parent(
            &selected,
            "parent-model",
            None,
            true,
            Some("build"),
        );
        assert!(explanation.contains("agent_reason=inherited parent agent type 'build'"));
        assert!(explanation.contains("model_reason=inherited parent agent current model"));
        assert!(!explanation.contains("score="));
    }

    #[test]
    fn auto_selection_respects_explicit_sharp_and_contract_bound_agents() {
        let all_agents = manifests();
        for requested in ["SHARP", "audit"] {
            for parent in [Some("build"), Some("missing"), None] {
                let selected = select_subagent_for_parent(
                    &all_agents,
                    Some(requested),
                    parent,
                    DESCRIPTION,
                    PROMPT,
                )
                .unwrap();
                assert!(selected.agent.name.eq_ignore_ascii_case(requested));
                assert!(!selected.auto_selected);
                let explanation = build_selection_explanation_for_parent(
                    &selected,
                    "chosen-model",
                    Some("chosen-model"),
                    false,
                    parent,
                );
                assert!(explanation.contains("agent_reason=explicit agent override"));
                assert!(explanation.contains("model_reason=explicit model override"));
            }
        }
    }

    #[test]
    fn auto_selection_rejects_ineligible_parent_instead_of_picking_sharp() {
        for (field, value, reason) in [
            ("disabled", serde_json::json!(true), "disabled"),
            ("hidden", serde_json::json!(true), "hidden"),
            ("mode", serde_json::json!("primary"), "not a subagent"),
            (
                "auto_select",
                serde_json::json!(false),
                "auto_select: false",
            ),
        ] {
            let mut all_agents = manifests();
            let mut parent = serde_json::to_value(&all_agents[0]).unwrap();
            parent[field] = value;
            all_agents[0] = serde_json::from_value(parent).unwrap();
            let error =
                select_subagent_for_parent(&all_agents, None, Some("build"), DESCRIPTION, PROMPT)
                    .unwrap_err();
            assert!(error.contains("parent agent 'build'"), "{error}");
            assert!(error.contains(reason), "{error}");
            assert!(error.contains("explicitly in the agent field"), "{error}");
        }
        let all_agents = manifests();
        for (parent, reason) in [("missing", "unavailable"), ("audit", "auto_select: false")] {
            let error =
                select_subagent_for_parent(&all_agents, None, Some(parent), DESCRIPTION, PROMPT)
                    .unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn auto_selection_sharp_parent_keeps_its_own_identity() {
        let all_agents = manifests();
        let selected = select_subagent_for_parent(
            &all_agents,
            None,
            Some("SHARP"),
            "Build",
            "Build a project",
        )
        .unwrap();
        assert_eq!(selected.agent.name, "sharp");
        assert!(selected.auto_selected);
    }

    #[test]
    fn auto_selection_missing_parent_identity_keeps_documented_scoring_fallback() {
        let all_agents = manifests();
        for parent in [None, Some(""), Some("  ")] {
            let selected =
                select_subagent_for_parent(&all_agents, None, parent, DESCRIPTION, PROMPT).unwrap();
            assert_eq!(selected.agent.name, "sharp");
            let explanation = build_selection_explanation_for_parent(
                &selected,
                "parent-model",
                None,
                true,
                parent,
            );
            assert!(explanation.contains("parent agent unavailable; score="));
        }
    }
}
