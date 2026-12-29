use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use tokio::time::{Instant, MissedTickBehavior, interval, timeout};

use crate::ai::{confirmation::ConfirmationChannel, driver::runtime_ctx};

use super::super::app_server::{
    AppServer, AppServerError, AppServerThread, AppServerThreadOpen, AppServerTurn,
    AppServerTurnId, AppServerTurnStatus, AppServerTurnUsage,
    events::{AppServerCompaction, AppServerEvent, AppServerEventKind, AppServerEvents},
};
use super::super::backend::{BackendId, UsageSettlement};
use super::{
    ActiveItems, AttemptFailure, EXEC_POLL_INTERVAL, EvidenceSlot, ExecLaunch, ExecOutcome,
    ExecProfile, ExecTimeouts, ExternalSubagentSpec, SessionSlot, args, backend_session,
    events::publish_completed_message, lock_unpoisoned, publish_activity, publish_session,
    truncate_head, writable_roots,
};

const TERMINAL_GRACE: Duration = Duration::from_millis(160);
const INTERRUPT_GRACE: Duration = Duration::from_secs(1);

#[derive(Clone)]
pub(super) struct WorkerTransport {
    channel: Option<ConfirmationChannel>,
    shutdown: Arc<AtomicBool>,
}

impl WorkerTransport {
    pub(super) fn current() -> Self {
        Self {
            channel: ConfirmationChannel::inherited_worker(),
            shutdown: runtime_ctx::try_current()
                .map(|ctx| ctx.app_proto.shutdown.clone())
                .unwrap_or_default(),
        }
    }

    pub(super) fn stopping(&self, cancel: &AtomicBool) -> bool {
        cancel.load(Ordering::Acquire) || self.shutdown.load(Ordering::Acquire)
    }

    pub(super) async fn wait_for_stop(&self, cancel: &AtomicBool) {
        while !self.stopping(cancel) {
            tokio::time::sleep(EXEC_POLL_INTERVAL).await;
        }
    }

    pub(super) async fn run_attempt(
        &self,
        profile: &ExecProfile,
        spec: &ExternalSubagentSpec,
        launch: ExecLaunch,
        cancel: &Arc<AtomicBool>,
        binary: &str,
        timeouts: ExecTimeouts,
        session_slots: &[SessionSlot],
        evidence: Option<&EvidenceSlot>,
        settlement: Option<&UsageSettlement>,
    ) -> Result<ExecOutcome, AttemptFailure> {
        let backend = profile.backend;
        let name = backend.as_str();
        let cancelled = || AttemptFailure::permanent(format!("{name} subagent cancelled"));
        let roots = writable_roots(spec, &launch);
        let mcp = args::session_mcp_config_override(spec);
        publish_activity(
            spec,
            &format!("starting {name}"),
            &format!("launching {name} app-server"),
        );
        let open = async {
            let (server, events) =
                AppServer::connect_configured(backend, &launch.cwd, Some(binary), mcp.as_deref())
                    .await?;
            let thread = server
                .open_worker_thread(
                    spec.resume_session.as_deref(),
                    spec.model.as_deref(),
                    launch.sandbox,
                    &roots,
                )
                .await?;
            match thread {
                AppServerThreadOpen::Ready(thread) => Ok((server, events, thread)),
                AppServerThreadOpen::Missing(error) => Err(AppServerError::Remote(error)),
            }
        };
        let (server, mut events, thread) = tokio::select! {
            biased;
            _ = self.wait_for_stop(cancel) => return Err(cancelled()),
            result = timeout(timeouts.startup, open) => match result {
                Ok(Ok(opened)) => opened,
                Ok(Err(error)) => return Err(startup_failure(backend, error)),
                Err(_) => return Err(AttemptFailure {
                    message: format!("{name} app-server did not open a thread within {}s", timeouts.startup.as_secs()),
                    retryable: true,
                }),
            }
        };
        if spec.resume_session.is_none()
            && let Some(history) = spec.parent_history.clone()
        {
            let record_launch = profile.record_launch;
            let thread_id = thread.id.clone();
            let writer = tokio::task::spawn_blocking(move || {
                record_launch(&history, &thread_id, &launch, true)?;
                launch.keep_recorded_cwd();
                Ok::<_, std::io::Error>(())
            });
            let result = tokio::select! {
                biased;
                _ = self.wait_for_stop(cancel) => return Err(cancelled()),
                result = writer => result,
            };
            result
                .unwrap_or_else(|error| Err(std::io::Error::other(error)))
                .map_err(|error| {
                    AttemptFailure::permanent(format!(
                        "Could not save the {name} thread launch record: {error}"
                    ))
                })?;
        }
        publish_session(session_slots, &thread.id);

        let source = runtime_ctx::try_subagent_task_id()
            .map_or_else(|| "subagent".to_owned(), |id| format!("subagent {id}"));
        let confirmations = self
            .channel
            .clone()
            .map(|channel| {
                server.forward_confirmations(
                    &thread.id,
                    &source,
                    channel,
                    cancel.clone(),
                    self.shutdown.clone(),
                )
            })
            .transpose()
            .map_err(|error| AttemptFailure::permanent(format!("{name}: {error}")))?;
        let mut turn = WorkerTurn::default();
        let mut usage = AppServerTurnUsage::new(settlement, &thread.model, thread.usage_baseline);
        events.track_items();
        let result = self
            .run_turn(
                &server,
                &mut events,
                &thread,
                spec,
                backend,
                cancel,
                timeouts,
                &mut turn,
                &mut usage,
                || {
                    if let Some(confirmations) = &confirmations {
                        confirmations.close();
                    }
                },
            )
            .await;
        if let Some(confirmations) = confirmations {
            confirmations.finish().await;
        }
        if turn.terminal.is_some()
            && let Some(id) = turn.active
        {
            usage.finish_turn(|| id.usage_receipt(backend));
        }
        let outcome = ExecOutcome {
            result: turn.messages.last().cloned().unwrap_or_default(),
            messages: turn.messages,
            is_error: result.is_err(),
            session_id: Some(thread.id),
            num_turns: turn
                .terminal
                .filter(|(status, _)| *status == AppServerTurnStatus::Completed)
                .map(|_| 1),
            input_tokens: usage.reported.prompt_tokens,
            output_tokens: usage.reported.completion_tokens,
        };
        if let Some(slot) = evidence {
            *lock_unpoisoned(slot) = Some(outcome.clone());
        }
        // A transport failure after submission can leave a turn or approved
        // operation recorded. Replaying the prompt could repeat that work.
        result.map(|()| outcome).map_err(AttemptFailure::permanent)
    }

    async fn run_turn(
        &self,
        server: &AppServer,
        events: &mut AppServerEvents,
        thread: &AppServerThread,
        spec: &ExternalSubagentSpec,
        backend: BackendId,
        cancel: &AtomicBool,
        timeouts: ExecTimeouts,
        turn: &mut WorkerTurn,
        usage: &mut AppServerTurnUsage<'_>,
        close_confirmations: impl Fn(),
    ) -> Result<(), String> {
        let name = backend.as_str();
        let images = if spec.resume_session.is_none() {
            spec.image_files
                .iter()
                .map(std::path::PathBuf::from)
                .collect()
        } else {
            Vec::new()
        };
        let prompt = args::prompt_payload(spec);
        let start = async {
            if self.stopping(cancel) {
                return None;
            }
            Some(
                server
                    .start_turn(
                        &thread.id,
                        &prompt,
                        &images,
                        spec.reasoning_effort.as_deref(),
                        None,
                    )
                    .await,
            )
        };
        tokio::pin!(start);
        let mut start_pending = true;
        let mut stop: Option<(Instant, String)> = None;
        let mut interrupt = None;
        let mut interrupt_sent = false;
        let mut tick = interval(EXEC_POLL_INTERVAL);
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
        let mut last_event = Instant::now();
        publish_activity(
            spec,
            &format!("waiting for {name} startup"),
            "waiting for first backend event",
        );
        loop {
            let failure = tokio::select! {
                biased;
                _ = tick.tick() => {
                    if stop.as_ref().is_some_and(|(deadline, _)| Instant::now() >= *deadline) {
                        break;
                    }
                    if stop.is_none() && self.stopping(cancel) {
                        Some(format!("{name} subagent cancelled"))
                    } else if let Some((_, at)) = turn.terminal {
                        if at.elapsed() >= TERMINAL_GRACE {
                            break;
                        }
                        None
                    } else if stop.is_none() && turn.active.is_some() && turn.items.phase().is_none()
                        && !turn.compacting && last_event.elapsed() >= timeouts.idle
                    {
                        Some(format!("{name} emitted no events for {}s while awaiting a backend response", timeouts.idle.as_secs()))
                    } else {
                        None
                    }
                }
                started = &mut start, if start_pending => {
                    start_pending = false;
                    match started {
                        None => return Err(format!("{name} subagent cancelled")),
                        Some(Err(error)) => Some(live_error(name, server, error)),
                        Some(Ok(AppServerTurn { id, .. })) if turn.active.as_ref().is_some_and(|active| *active != id) => {
                            Some(format!("{name} app-server acknowledged a different turn"))
                        }
                        Some(Ok(AppServerTurn { id, status, error })) => {
                            turn.admit(spec, id);
                            last_event = Instant::now();
                            if status != AppServerTurnStatus::InProgress {
                                turn.finish(status, error);
                            }
                            None
                        }
                    }
                }
                _ = async { interrupt.as_mut().unwrap().await }, if interrupt.is_some() => {
                    interrupt = None;
                    None
                }
                event = events.next() => {
                    let event = match event {
                        Ok(event) => event,
                        Err(_) if stop.is_some() || turn.terminal.is_some() => break,
                        Err(error) => return Err(live_error(name, server, error)),
                    };
                    if event.turn.thread_id != thread.id {
                        continue;
                    }
                    if matches!(event.kind, AppServerEventKind::TurnStarted) && turn.active.is_none() {
                        turn.admit(spec, event.turn.clone());
                    }
                    if turn.active.as_ref() != Some(&event.turn) {
                        continue;
                    }
                    last_event = Instant::now();
                    turn.observe(spec, backend, event, usage);
                    None
                }
            };
            if let Some(failure) = failure
                && stop.is_none()
            {
                // Withdraw the prompt immediately. Keep consuming notifications while the
                // backend handles the interrupt, including usage written after its turn ends.
                close_confirmations();
                stop = Some((Instant::now() + INTERRUPT_GRACE, failure));
            }
            if stop.is_some()
                && !interrupt_sent
                && turn.terminal.is_none()
                && let Some(active) = turn.active.clone()
            {
                interrupt_sent = true;
                interrupt = Some(Box::pin(
                    async move { server.interrupt_turn(&active).await },
                ));
            }
        }
        if let Some((_, error)) = stop {
            return Err(error);
        }
        match (turn.terminal, turn.error.take()) {
            (_, Some(error)) => Err(format!("{name} turn failed: {error}")),
            (Some((AppServerTurnStatus::Interrupted, _)), _) => {
                Err(format!("{name} turn was interrupted"))
            }
            (Some((AppServerTurnStatus::Completed, _)), _) if !turn.messages.is_empty() => Ok(()),
            (Some((AppServerTurnStatus::Completed, _)), _) => {
                Err(format!("{name} produced an empty result"))
            }
            _ => Err(format!("{name} did not complete its app-server turn")),
        }
    }
}

#[derive(Default)]
struct WorkerTurn {
    active: Option<AppServerTurnId>,
    items: ActiveItems,
    messages: Vec<String>,
    error: Option<String>,
    terminal: Option<(AppServerTurnStatus, Instant)>,
    terminal_notified: bool,
    compacting: bool,
}

impl WorkerTurn {
    fn admit(&mut self, spec: &ExternalSubagentSpec, id: AppServerTurnId) {
        if self.active.is_none() {
            backend_session::DeferredNotes::consume_after_spawn(&spec.side_note_files);
            self.active = Some(id);
        }
    }

    fn finish(&mut self, status: AppServerTurnStatus, error: Option<String>) {
        self.terminal.get_or_insert((status, Instant::now()));
        if error.is_some() {
            self.error = error;
        }
    }

    fn observe(
        &mut self,
        spec: &ExternalSubagentSpec,
        backend: BackendId,
        event: AppServerEvent,
        usage: &mut AppServerTurnUsage<'_>,
    ) {
        use AppServerEventKind::*;
        let activity = match event.kind {
            TurnStarted => Some("turn started".to_owned()),
            TurnCompleted { status, error } => {
                self.finish(status, error);
                (!std::mem::replace(&mut self.terminal_notified, true))
                    .then(|| "turn finished".to_owned())
            }
            MessageStarted { item_id, .. } | MessageDelta { item_id, .. } => {
                self.items.start_item(item_id, "writing response");
                Some("writing response".to_owned())
            }
            MessageCompleted { item_id, text, .. } => {
                if self.items.complete_item(item_id) {
                    let remaining = publish_completed_message(spec, &text);
                    if !remaining.trim().is_empty() {
                        self.messages.push(remaining);
                    }
                }
                Some("assistant message completed".to_owned())
            }
            Activity {
                item_id,
                text,
                failed,
                started,
                phase,
            } => {
                if started {
                    self.items.start_item(item_id, phase);
                } else {
                    self.items.complete_item(item_id);
                }
                Some(if failed {
                    format!("failed: {text}")
                } else {
                    text
                })
            }
            ItemFinished { item_id } => {
                self.items.complete_item(item_id);
                Some("tool or reasoning completed".to_owned())
            }
            ItemStarted { item_id, phase } => {
                self.items.start_item(item_id, phase);
                Some(phase.to_owned())
            }
            Compaction(state) => {
                self.compacting = matches!(
                    state,
                    AppServerCompaction::Waiting | AppServerCompaction::Started
                );
                Some("compacting context".to_owned())
            }
            Usage(update) => {
                usage.observe(update, || event.turn.usage_receipt(backend));
                None
            }
            Error {
                message,
                will_retry,
            } => {
                if !will_retry {
                    self.error = Some(message.clone());
                }
                Some(message)
            }
            UserMessageStarted { .. } => None,
        };
        if let Some(activity) = activity {
            let phase = self.items.phase().unwrap_or("waiting for backend");
            publish_activity(spec, phase, &activity);
        }
    }
}

fn startup_failure(backend: BackendId, error: AppServerError) -> AttemptFailure {
    let name = backend.as_str();
    if matches!(error, AppServerError::Unsupported(_)) {
        return AttemptFailure::permanent(format!(
            "{name} agent-team confirmation forwarding requires a CLI version with app-server support: {error}"
        ));
    }
    let retryable = matches!(error, AppServerError::Timeout(_));
    AttemptFailure {
        message: format!("{name} could not open an app-server thread: {error}"),
        retryable,
    }
}

fn live_error(name: &str, server: &AppServer, error: AppServerError) -> String {
    let stderr = server.stderr_tail();
    let detail = truncate_head(stderr.trim(), 1000);
    if detail.is_empty() {
        format!("{name}: {error}")
    } else {
        format!("{name}: {error}\n{detail}")
    }
}

#[cfg(all(test, unix))]
mod tests;
