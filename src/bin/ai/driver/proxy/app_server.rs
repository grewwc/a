use std::{
    future::Future,
    io,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use rust_tools::commonw::FastSet;
use tokio::time::{Instant, MissedTickBehavior, interval, timeout};

use crate::ai::{
    background::{self, ServeLiveKind},
    history::{
        Message, ProxyDeliveryAttempt, ProxyMessagePhase, clear_proxy_delivery_attempt,
        commit_proxy_steer, read_proxy_delivery_attempt, read_proxy_delivery_reply,
        save_proxy_delivery_reply, settle_proxy_delivery_reply,
    },
    tools::task_tools::{
        UsageSettlement,
        app_server::{
            AppServer, AppServerError, AppServerThread, AppServerThreadOpen, AppServerTurn,
            AppServerTurnId, AppServerTurnStatus, AppServerTurnUsage, ConfirmationChannel,
            SteerHistory, SteerId, SteerOutcome, SteerRequest,
            events::{AppServerCompaction, AppServerEventKind, AppServerEvents, AppServerMessage},
        },
    },
};

use super::{
    App, BackendId, ExecutionIdentity, LlmUsageAccount, PendingSideNotes, ProxyInput, ProxyLaunch,
    SessionStore, app_configured_write_roots, append_proxy_reply, append_serve_input,
    commit_side_note_snapshot, next_uncommitted_proxy_side_note, notice, prepare_proxy_input,
    proxy_side_note_delivery_message, publish_proxy_note,
    reply::{DraftRetention, Reply, ReplyCheckpoint},
    report_error, sanitize_for_terminal, save_proxy_thread,
};

const CONTROL_INTERVAL: Duration = Duration::from_millis(80);
const TERMINAL_GRACE: Duration = Duration::from_millis(160);
const STEER_RECEIPT_GRACE: Duration = Duration::from_secs(1);
const INTERRUPT_GRACE: Duration = Duration::from_secs(2);
const RECOVERY_TIMEOUT: Duration = Duration::from_secs(3);
const CONTINUATION_PROMPT: &str = "Continue from where you stopped and finish the remaining work without repeating completed work.";

struct Connection {
    server: AppServer,
    events: AppServerEvents,
    thread: AppServerThread,
    seen_turns: FastSet<String>,
}

impl Connection {
    fn new(server: AppServer, events: AppServerEvents, thread: AppServerThread) -> Self {
        Self {
            server,
            events,
            thread,
            seen_turns: FastSet::default(),
        }
    }
}

pub(super) async fn relay(
    app: &mut App,
    prompt: &str,
    input: &ProxyInput,
    cwd: &Path,
    identity: &ExecutionIdentity,
    account: &LlmUsageAccount,
    serve_child: bool,
) -> io::Result<bool> {
    let saved_thread = app
        .proxy_mode
        .as_ref()
        .and_then(|mode| mode.thread.as_ref())
        .map(|thread| thread.id.clone());
    let roots = app_configured_write_roots(cwd, app);
    let launch = ProxyLaunch {
        cwd,
        writable_roots: &roots,
        images: &input.paths,
        session_id: saved_thread.as_deref(),
        identity,
    };
    let mut unresolved = if serve_child {
        read_proxy_delivery_attempt(&app.session_history_file)?
    } else {
        None
    };
    let (mut connection, replaced_missing_thread) = match open_for_submission(app, &launch).await {
        Ok(Some(opened)) => opened,
        Ok(None) => return Ok(false),
        Err(error) => {
            if serve_child {
                append_serve_input(app, prompt, identity.backend, &input.captured)?;
            }
            let compatibility = if matches!(error, AppServerError::Unsupported(_)) {
                " Proxy confirmations require a CLI version with app-server support."
            } else {
                ""
            };
            report_error(format!(
                "[proxy] {}: {}{compatibility}",
                identity.backend.as_str(),
                sanitize_for_terminal(&error.to_string())
            ))?;
            return Ok(false);
        }
    };
    if saved_thread.as_deref() != Some(connection.thread.id.as_str()) {
        // A missing thread leaves receipt-based delivery ambiguous.
        if replaced_missing_thread
            && let Some(attempt) = unresolved.as_ref()
            && attempt.submission_id.is_none()
            && attempt.backend == identity.backend.as_str()
            && Some(attempt.thread_id.as_str()) == saved_thread.as_deref()
        {
            // Clear the old attempt before publishing the replacement so a failed save is retryable.
            clear_proxy_delivery_attempt(&app.session_history_file, attempt)?;
            unresolved = None;
        }
        save_proxy_thread(app, cwd, identity, Some(&connection.thread.id))?;
    }

    let assets = SessionStore::new(&app.config.history_file).session_assets_dir(&app.session_id);
    let usage = UsageSettlement::new(
        account.clone(),
        connection.thread.model.clone(),
        identity.backend.resolve().proxy_usage_source(),
    )
    .ok_or_else(|| io::Error::other("proxy turn cancelled during shutdown"))?;
    let context = Context {
        history: &app.session_history_file,
        assets: &assets,
        cwd,
        identity,
        usage: &usage,
        cancel: &app.cancel_stream,
        shutdown: &app.shutdown,
        serve_child,
    };
    let queue_ready = match unresolved {
        Some(attempt) => context.recover(&connection, &attempt, None).await?,
        None => true,
    };
    let mut reply = if serve_child {
        Reply::new(Some(append_serve_input(
            app,
            prompt,
            identity.backend,
            &input.captured,
        )?))
    } else {
        Reply::terminal()
    };
    if !queue_ready {
        context.note_status("A side note is awaiting delivery confirmation.");
    }
    let mut pending: Option<PendingSideNotes> = None;
    let mut continuations = 0;
    let mut original_error: Option<String> = None;
    loop {
        let batch = pending.take();
        let note = batch.as_ref();
        let note_input = note
            .map(|batch| {
                prepare_proxy_input(&batch.notes()[0].content, &[], context.cwd, context.assets)
            })
            .transpose()?;
        let current_input = note_input.as_ref().unwrap_or(input);
        let (text, images) = if continuations == 0 {
            (current_input.text.as_str(), current_input.paths.as_slice())
        } else {
            (CONTINUATION_PROMPT, &[][..])
        };
        let reservation = note
            .map(|batch| {
                context.reserve_delivery(&connection.server, batch, &connection.thread.id, None)
            })
            .transpose()?;
        let deferred = note
            .zip(reservation.as_ref())
            .map(|(batch, (attempt, submission))| DeferredDelivery {
                batch,
                attempt,
                submission,
            });
        let preceding_input = reply.input_id;
        let continued_input = preceding_input.filter(|_| continuations > 0);
        let mut result = context
            .run_turn(
                &mut connection,
                text,
                images,
                &mut reply,
                serve_child && queue_ready,
                deferred,
            )
            .await?;
        let mut ready = queue_ready;
        let attempt = if serve_child && queue_ready {
            read_proxy_delivery_attempt(context.history)?
        } else {
            None
        };
        if let Some(attempt) = &attempt {
            // Close the original server before a thread-wide scan if it
            // could still write the opening item of an unfinished turn.
            if result.lost_connection || (attempt.turn_id.is_none() && !result.backend_completed())
            {
                let recovered = if context.stopping() {
                    false
                } else {
                    drop(connection);
                    context
                        .recover_disconnected(&launch, attempt, Some(&mut reply))
                        .await?
                };
                result.continuation_for(
                    &reply,
                    original_error
                        .as_deref()
                        .filter(|_| reply.input_id == preceding_input),
                );
                if reply.input_id.is_some() {
                    context.commit_reply(
                        &mut reply,
                        &result,
                        continued_input,
                        (!recovered).then_some(attempt),
                    )?;
                }
                return context.finish_failed(result);
            }
            ready = context
                .recover(&connection, attempt, Some(&mut reply))
                .await?;
            if !ready {
                context.note_status("A side note is awaiting delivery confirmation.");
            }
        }
        if reply.input_id != preceding_input {
            continuations = 0;
            original_error = None;
        }
        let continuation = result.continuation_for(&reply, original_error.as_deref());
        let admitted = !serve_child || reply.input_id.is_some();
        let can_follow_up = admitted
            && ready
            && !result.defer_queue
            && !context.stopping()
            && (result.completed() || (continuation.is_some() && !result.lost_connection));
        // Commit visible output before propagating a queue read error.
        let next_note = if serve_child && can_follow_up {
            next_uncommitted_proxy_side_note(context.history)
        } else {
            Ok(None)
        };
        if can_follow_up
            && matches!(next_note, Ok(None))
            && continuation.is_some_and(|reason| continuations < reason.limit())
        {
            if continuations == 0 {
                original_error = result.error.take();
            }
            continuations += 1;
            reply.begin_continuation();
            continue;
        }
        if serve_child && admitted {
            context.commit_reply(
                &mut reply,
                &result,
                continued_input,
                attempt.as_ref().filter(|_| !ready),
            )?;
        }
        if !serve_child && result.completed() && !reply.has_turn_output(true) {
            result.error = Some("The backend turn ended without an assistant reply.".to_owned());
        }
        pending = next_note?;
        if pending.is_none() || context.stopping() {
            return if admitted && result.completed() && !context.stopping() {
                Ok(true)
            } else {
                context.finish_failed(result)
            };
        }
        reply = Reply::new(None);
        continuations = 0;
        original_error = None;
    }
}

async fn open_for_submission(
    app: &App,
    launch: &ProxyLaunch<'_>,
) -> Result<Option<(Connection, bool)>, AppServerError> {
    let open = async {
        let (server, events) = AppServer::connect(launch.identity.backend, launch.cwd).await?;
        let mut thread = server.open_thread(launch, None).await?;
        let replaced_missing_thread = matches!(thread, AppServerThreadOpen::Missing(_));
        if replaced_missing_thread {
            notice(&format!(
                "[proxy] The {} session could not be resumed. Starting a new session.",
                launch.identity.backend.as_str()
            ));
            thread = server
                .open_thread(
                    &ProxyLaunch {
                        session_id: None,
                        ..*launch
                    },
                    None,
                )
                .await?;
        }
        match thread {
            AppServerThreadOpen::Ready(thread) => Ok(Some((
                Connection::new(server, events, thread),
                replaced_missing_thread,
            ))),
            AppServerThreadOpen::Missing(error) => Err(AppServerError::Remote(error)),
        }
    };
    tokio::select! {
        result = open => result,
        _ = wait_for_stop(&app.cancel_stream, &app.shutdown) => Ok(None),
    }
}

async fn wait_for_stop(cancel: &AtomicBool, shutdown: &AtomicBool) {
    while !cancel.load(Ordering::Acquire) && !shutdown.load(Ordering::Acquire) {
        tokio::select! {
            _ = super::super::signal::request_interrupt_notify().notified() => {}
            _ = tokio::time::sleep(CONTROL_INTERVAL) => {}
        }
    }
}

struct Context<'a> {
    history: &'a Path,
    assets: &'a Path,
    cwd: &'a Path,
    identity: &'a ExecutionIdentity,
    usage: &'a UsageSettlement,
    cancel: &'a Arc<AtomicBool>,
    shutdown: &'a Arc<AtomicBool>,
    serve_child: bool,
}

#[derive(Default)]
struct TurnResult {
    terminal_status: Option<AppServerTurnStatus>,
    lost_connection: bool,
    defer_queue: bool,
    error: Option<String>,
    steer_checkpoint: Option<ReplyCheckpoint>,
}

impl TurnResult {
    fn backend_completed(&self) -> bool {
        self.terminal_status == Some(AppServerTurnStatus::Completed)
    }

    fn completed(&self) -> bool {
        self.backend_completed() && self.error.is_none()
    }

    /// Classify only after the live receipt or recovered history has assigned the output.
    fn continuation_for(
        &mut self,
        reply: &Reply,
        original_error: Option<&str>,
    ) -> Option<Continuation> {
        if let Some(error) = original_error
            && self.completed()
            && !reply.has_turn_output(false)
        {
            self.error = Some(error.to_owned());
            return None;
        }
        match self.terminal_status {
            Some(AppServerTurnStatus::Failed) if reply.has_turn_output(true) => {
                Some(Continuation::FailedWithProgress)
            }
            Some(AppServerTurnStatus::Completed)
                if self.completed()
                    && matches!(
                        reply.last_completed_phase(),
                        Some(ProxyMessagePhase::Commentary | ProxyMessagePhase::PartialAnswer)
                    ) =>
            {
                self.error =
                    Some("The backend turn ended with a nonfinal assistant message.".to_owned());
                Some(Continuation::NonfinalPhase)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum Continuation {
    FailedWithProgress,
    NonfinalPhase,
}

impl Continuation {
    fn limit(self) -> usize {
        match self {
            Self::FailedWithProgress => 1,
            Self::NonfinalPhase => 2,
        }
    }
}

type Request<'a, T> = Pin<Box<dyn Future<Output = Result<T, AppServerError>> + Send + 'a>>;

struct InFlight {
    batch: PendingSideNotes,
    record: ProxyDeliveryAttempt,
    request: SteerRequest,
    preceding_reply: ReplyCheckpoint,
}

#[derive(Clone, Copy)]
struct DeferredDelivery<'a> {
    batch: &'a PendingSideNotes,
    attempt: &'a ProxyDeliveryAttempt,
    submission: &'a SteerId,
}

impl Context<'_> {
    fn stopping(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.shutdown.load(Ordering::Acquire)
    }

    fn backend(&self) -> BackendId {
        self.identity.backend
    }

    fn message(&self, detail: &str) -> String {
        format!(
            "[proxy] {}: {}",
            self.backend().as_str(),
            sanitize_for_terminal(detail)
        )
    }

    fn note_status(&self, detail: &str) {
        let message = self.message(detail);
        if background::serve_live_streaming() {
            background::publish_serve_json_frame(ServeLiveKind::RequestError, &message);
        } else {
            notice(&message);
        }
    }

    fn finish_failed(&self, result: TurnResult) -> io::Result<bool> {
        if let Some(error) = result.error {
            report_error(self.message(&error))?;
        } else if self.stopping() {
            notice(&format!("[proxy] {} interrupted.", self.backend().as_str()));
        }
        Ok(false)
    }

    fn commit_reply(
        &self,
        reply: &mut Reply,
        result: &TurnResult,
        continued_input: Option<i64>,
        unresolved: Option<&ProxyDeliveryAttempt>,
    ) -> io::Result<()> {
        // Tool activity can confirm a continuation while its assistant text exists only in deltas.
        let retention = DraftRetention {
            for_turn: !result.completed(),
            for_continued_input: continued_input.is_some_and(|id| reply.input_id == Some(id)),
        };
        let pending_steer = result.steer_checkpoint.as_ref().zip(unresolved);
        if let Some((before, attempt)) = pending_steer
            && attempt.submission_id.is_none()
        {
            let draft = reply.pending_draft(retention)?;
            if reply.seal_before_steer(before) {
                save_proxy_delivery_reply(
                    self.history,
                    attempt,
                    &reply.output.answer,
                    reply.metadata(),
                    draft,
                )?;
                reply.print_if_plain();
            }
            return Ok(());
        }
        // A validated receipt can split a TraeCLI reply. While delivery is
        // unresolved, keep completed messages on the last confirmed input.
        if !reply.seal(retention.for_original_input() && pending_steer.is_none()) {
            return Ok(());
        }
        append_proxy_reply(
            self.history,
            None,
            reply.output.answer.clone(),
            reply.metadata(),
        )?;
        reply.print_if_plain();
        Ok(())
    }

    fn commit_steer(
        &self,
        batch: &PendingSideNotes,
        attempt: &ProxyDeliveryAttempt,
        mut reply: Option<&mut Reply>,
        retain_drafts: bool,
    ) -> io::Result<i64> {
        let message_id = self.commit_delivery(batch, |note| {
            let preceding_reply = reply.as_deref_mut().and_then(|reply| {
                let had_output = reply.seal(retain_drafts);
                had_output.then(|| (reply.output.answer.clone(), reply.metadata()))
            });
            commit_proxy_steer(self.history, attempt, preceding_reply, note)
        })?;
        if let Some(reply) = reply {
            reply.print_if_plain();
            reply.start_next_segment(message_id);
        }
        publish_proxy_note(batch, Some(message_id));
        Ok(message_id)
    }

    fn commit_delivery(
        &self,
        batch: &PendingSideNotes,
        commit: impl FnOnce(&Message) -> io::Result<i64>,
    ) -> io::Result<i64> {
        let mut message_id = None;
        let committed = commit_side_note_snapshot(batch, None, |notes| {
            let note = &notes[0];
            let message = proxy_side_note_delivery_message(
                note.content.clone(),
                &note.from,
                batch.delivery_id(),
            );
            message_id = Some(commit(&message)?);
            Ok(())
        })?;
        if committed == 0 {
            return Err(io::Error::other(
                "side-note queue changed before confirmation",
            ));
        }
        Ok(message_id.expect("queue acknowledgement follows the transcript commit"))
    }

    fn settle_saved_reply(
        &self,
        attempt: &ProxyDeliveryAttempt,
        delivery: Option<(&PendingSideNotes, &FastSet<String>)>,
    ) -> io::Result<bool> {
        let Some(saved) = read_proxy_delivery_reply(self.history)? else {
            return Ok(false);
        };
        let (mut reply, retention) = Reply::from_pending_draft(saved.draft)?;
        if let Some((batch, following_items)) = delivery {
            let mut following = reply.take_following(following_items);
            reply.seal(true);
            let following = following
                .seal(retention.for_turn)
                .then(|| (following.output.answer.as_str(), following.metadata()));
            let note_id = self.commit_delivery(batch, |note| {
                settle_proxy_delivery_reply(
                    self.history,
                    attempt,
                    saved.prefix_message_id,
                    &reply.output.answer,
                    reply.metadata(),
                    Some(note),
                    following,
                )
                .map(|id| id.expect("recovered steer appends its user row"))
            })?;
            publish_proxy_note(batch, Some(note_id));
        } else {
            // Complete history proved the steer was never delivered.
            reply.seal(retention.for_original_input());
            settle_proxy_delivery_reply(
                self.history,
                attempt,
                saved.prefix_message_id,
                &reply.output.answer,
                reply.metadata(),
                None,
                None,
            )?;
        }
        Ok(true)
    }

    async fn recover(
        &self,
        connection: &Connection,
        attempt: &ProxyDeliveryAttempt,
        reply: Option<&mut Reply>,
    ) -> io::Result<bool> {
        if attempt.submission_id.is_some()
            || attempt.backend != self.backend().as_str()
            || attempt.thread_id != connection.thread.id
        {
            // TraeCLI 0.226 exposes admission IDs on receipts, but not on history items.
            return Ok(false);
        }
        let lookup = connection.server.steer_history(
            &connection.thread,
            attempt.turn_id.as_deref(),
            &attempt.delivery_id,
        );
        match timeout(RECOVERY_TIMEOUT, lookup).await {
            Ok(Ok(SteerHistory::NotWritten)) => {
                if reply.is_some() || !self.settle_saved_reply(attempt, None)? {
                    clear_proxy_delivery_attempt(self.history, attempt)?;
                }
            }
            Ok(Ok(SteerHistory::Written {
                following_items, ..
            })) => {
                let Some(batch) = next_uncommitted_proxy_side_note(self.history)? else {
                    return Ok(false);
                };
                if batch.delivery_id() != attempt.delivery_id {
                    return Ok(false);
                }
                if attempt.turn_id.is_none() {
                    // A recovered opening note owns the reply already buffered for its turn.
                    let input_id = self.commit_steer(&batch, attempt, None, false)?;
                    if let Some(reply) = reply {
                        reply.bind_input(input_id);
                    }
                } else if let Some(reply) = reply {
                    let mut following = reply.take_following(&following_items);
                    let input_id = self.commit_steer(&batch, attempt, Some(reply), true)?;
                    following.bind_input(input_id);
                    *reply = following;
                } else if !self.settle_saved_reply(attempt, Some((&batch, &following_items)))? {
                    self.commit_steer(&batch, attempt, None, false)?;
                }
            }
            Ok(Ok(SteerHistory::Unknown)) | Err(_) => return Ok(false),
            Ok(Err(error)) => {
                self.note_status(&format!("Could not verify side-note delivery: {error}"));
                return Ok(false);
            }
        }
        Ok(true)
    }

    async fn recover_disconnected(
        &self,
        launch: &ProxyLaunch<'_>,
        attempt: &ProxyDeliveryAttempt,
        reply: Option<&mut Reply>,
    ) -> io::Result<bool> {
        if attempt.backend == self.backend().as_str() && attempt.submission_id.is_none() {
            let reconnect = async {
                let (server, events) = AppServer::connect(self.backend(), launch.cwd).await?;
                let resumed = ProxyLaunch {
                    session_id: Some(&attempt.thread_id),
                    ..*launch
                };
                match server.open_thread(&resumed, None).await? {
                    AppServerThreadOpen::Ready(thread) => {
                        Ok(Connection::new(server, events, thread))
                    }
                    AppServerThreadOpen::Missing(error) => Err(AppServerError::Remote(error)),
                }
            };
            if let Ok(Ok(connection)) = timeout(RECOVERY_TIMEOUT, reconnect).await
                && self.recover(&connection, attempt, reply).await?
            {
                return Ok(true);
            }
        }
        self.note_status("A side note is awaiting delivery confirmation.");
        Ok(false)
    }

    fn begin_steer(
        &self,
        server: &AppServer,
        turn: &AppServerTurnId,
        reply: &Reply,
    ) -> io::Result<Option<InFlight>> {
        let Some(batch) = next_uncommitted_proxy_side_note(self.history)? else {
            return Ok(None);
        };
        let input = prepare_proxy_input(&batch.notes()[0].content, &[], self.cwd, self.assets)?;
        let (record, id) =
            self.reserve_delivery(server, &batch, &turn.thread_id, Some(&turn.turn_id))?;
        let request = match server.request_steer(turn, &input.text, &input.paths, id) {
            Ok(request) => request,
            Err(error) => {
                // Enqueue failed before the transport could write this request.
                clear_proxy_delivery_attempt(self.history, &record)?;
                return Err(io::Error::other(error));
            }
        };
        Ok(Some(InFlight {
            batch,
            record,
            request,
            preceding_reply: reply.checkpoint(),
        }))
    }

    fn reserve_delivery(
        &self,
        server: &AppServer,
        batch: &PendingSideNotes,
        thread_id: &str,
        turn_id: Option<&str>,
    ) -> io::Result<(ProxyDeliveryAttempt, SteerId)> {
        let id = server.new_steer_id(batch.delivery_id());
        let record = ProxyDeliveryAttempt {
            backend: self.backend().as_str().to_owned(),
            thread_id: thread_id.to_owned(),
            turn_id: turn_id.map(str::to_owned),
            delivery_id: batch.delivery_id().to_owned(),
            submission_id: match &id {
                SteerId::SubmissionId(id) => Some(id.to_string()),
                SteerId::ClientUserMessageId(_) => None,
            },
        };
        batch.reserve_proxy_delivery(self.history, &record)?;
        Ok((record, id))
    }

    async fn run_turn(
        &self,
        connection: &mut Connection,
        text: &str,
        images: &[PathBuf],
        reply: &mut Reply,
        steer_enabled: bool,
        deferred: Option<DeferredDelivery<'_>>,
    ) -> io::Result<TurnResult> {
        let confirmations = ConfirmationChannel::current(!self.serve_child, false)
            .map(|channel| {
                connection.server.forward_confirmations(
                    &connection.thread.id,
                    "proxy",
                    channel,
                    Arc::clone(self.cancel),
                    Arc::clone(self.shutdown),
                )
            })
            .transpose();
        let confirmations = match confirmations {
            Ok(confirmations) => confirmations,
            Err(error) => {
                return Ok(TurnResult {
                    lost_connection: true,
                    error: Some(error.to_string()),
                    ..Default::default()
                });
            }
        };
        let result = self
            .run_turn_io(connection, text, images, reply, steer_enabled, deferred)
            .await;
        if let Some(confirmations) = confirmations {
            confirmations.finish().await;
        }
        result
    }

    async fn run_turn_io(
        &self,
        connection: &mut Connection,
        text: &str,
        images: &[PathBuf],
        reply: &mut Reply,
        mut steer_enabled: bool,
        deferred: Option<DeferredDelivery<'_>>,
    ) -> io::Result<TurnResult> {
        use AppServerEventKind::*;
        if self.stopping() {
            if let Some(deferred) = deferred {
                clear_proxy_delivery_attempt(self.history, deferred.attempt)?;
            }
            return Ok(TurnResult::default());
        }
        let server = &connection.server;
        let thread_id = &connection.thread.id;
        let start = server.start_turn(
            thread_id,
            text,
            images,
            self.identity.reasoning_effort.as_deref(),
            deferred.map(|delivery| delivery.submission),
        );
        tokio::pin!(start);
        let mut start_pending = true;
        let mut active: Option<AppServerTurnId> = None;
        let mut terminal = None;
        let mut notified_status = None;
        let mut interrupt_at = None;
        let mut interrupt: Option<Request<'_, ()>> = None;
        let mut interrupt_sent = false;
        let mut in_flight: Option<InFlight> = None;
        let mut result = TurnResult::default();
        let mut finished_items = FastSet::default();
        let mut previews = FastSet::default();
        let mut compacting = false;
        let mut usage = AppServerTurnUsage::new(
            Some(self.usage),
            &connection.thread.model,
            connection.thread.usage_baseline,
        );
        let mut tick = interval(CONTROL_INTERVAL);
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                biased;
                started = &mut start, if start_pending => {
                    start_pending = false;
                    match started {
                        Ok(AppServerTurn { id, status, error }) => {
                            if active.as_ref().is_some_and(|active| active != &id)
                                || connection.seen_turns.contains(&id.turn_id)
                            {
                                result.error = Some("turn/start acknowledged another turn".to_owned());
                                break;
                            }
                            if active.is_none() {
                                active = Some(id);
                            }
                            // Only TraeCLI's validated submission receipt confirms admission here.
                            // Codex's start response schedules work before its opening item is written.
                            if let Some(deferred) = deferred
                                && reply.input_id.is_none()
                                && matches!(deferred.submission, SteerId::SubmissionId(_))
                            {
                                reply.bind_input(self.commit_steer(deferred.batch, deferred.attempt, None, false)?);
                            }
                            if status != AppServerTurnStatus::InProgress && terminal.is_none() {
                                terminal = Some((status, Instant::now()));
                                result.error = error;
                            }
                        }
                        Err(error) => {
                            if let Some(deferred) = deferred
                                && reply.input_id.is_none() && error.rejects_input()
                            {
                                clear_proxy_delivery_attempt(self.history, deferred.attempt)?;
                            }
                            result.lost_connection = matches!(error, AppServerError::Transport(_));
                            result.error = Some(error.to_string());
                            break;
                        }
                    }
                }
                message = connection.events.next_message() => {
                    let event = match message {
                        Ok(AppServerMessage::Event(event)) => event,
                        Ok(AppServerMessage::SteerResponse(response)) => {
                            if in_flight.as_ref().is_some_and(|pending| pending.request.matches(&response)) {
                                let pending = in_flight.take().expect("received pending steer response");
                                match server.settle_steer(&pending.request, response) {
                                    Ok(SteerOutcome::Acknowledged) if pending.record.submission_id.is_some() => {
                                        self.commit_steer(&pending.batch, &pending.record, Some(reply), false)?;
                                    }
                                    Ok(SteerOutcome::Acknowledged) => in_flight = Some(pending),
                                    Ok(SteerOutcome::Rejected(_)) => {
                                        clear_proxy_delivery_attempt(self.history, &pending.record)?;
                                        steer_enabled = false;
                                    }
                                    Err(error) => {
                                        if error.rejects_input() {
                                            clear_proxy_delivery_attempt(self.history, &pending.record)?;
                                        } else {
                                            in_flight = Some(pending);
                                        }
                                        self.note_status(&format!("Side-note steer failed: {error}"));
                                        steer_enabled = false;
                                        result.defer_queue = true;
                                    }
                                }
                            }
                            continue;
                        }
                        Err(error) => {
                            result.lost_connection = true;
                            if terminal.is_none() && interrupt_at.is_none() {
                                result.error = Some(error.to_string());
                            }
                            break;
                        }
                    };
                    if &event.turn.thread_id != thread_id
                        || connection.seen_turns.contains(&event.turn.turn_id)
                    {
                        continue;
                    }
                    if active.is_none() && matches!(event.kind, TurnStarted) {
                        active = Some(event.turn.clone());
                    }
                    if active.as_ref() != Some(&event.turn) {
                        continue;
                    }
                    match event.kind {
                        TurnCompleted { status, error } => {
                            notified_status.get_or_insert(status);
                            terminal.get_or_insert((status, Instant::now()));
                            if let Some(error) = error {
                                result.error = Some(error);
                            }
                        }
                        MessageDelta { item_id, delta } if !finished_items.contains(&item_id) => {
                            reply.delta(item_id, &delta);
                        }
                        MessageStarted { item_id, phase } if !finished_items.contains(&item_id) => {
                            reply.start_message(item_id, phase);
                        }
                        MessageCompleted { item_id, text, phase } if finished_items.insert(item_id.clone()) => {
                            reply.complete_message(item_id, &text, phase);
                        }
                        UserMessageStarted { client_id: Some(client_id), .. }
                            if reply.input_id.is_none() && deferred.is_some_and(|deferred| {
                                deferred.attempt.submission_id.is_none()
                                    && deferred.attempt.delivery_id == client_id
                            }) =>
                        {
                            let deferred = deferred.expect("matched queued delivery");
                            reply.bind_input(self.commit_steer(deferred.batch, deferred.attempt, None, false)?);
                        }
                        UserMessageStarted { item_id, client_id: Some(client_id) }
                            if in_flight.as_ref().is_some_and(|pending| {
                                !item_id.is_empty() && pending.record.submission_id.is_none()
                                    && pending.record.delivery_id == client_id
                            }) =>
                        {
                            // The matching Codex user item proves delivery even before the RPC reply.
                            let pending = in_flight.take().expect("matched pending steer");
                            server.forget_steer(&pending.request);
                            self.commit_steer(&pending.batch, &pending.record, Some(reply), false)?;
                        }
                        Activity { item_id, text, failed, .. } if previews.insert((item_id.clone(), failed)) => {
                            let status = if failed { "Failed — " } else { "" };
                            let backend = self.backend().as_str();
                            reply.activity(backend, Some(item_id), format!("[{backend}] {status}{}", sanitize_for_terminal(&text)), failed);
                        }
                        Compaction(state) => {
                            if !compacting && state == AppServerCompaction::Waiting {
                                let backend = self.backend().as_str();
                                let status = format!("[{backend}] Waiting to compact context.");
                                if self.serve_child {
                                    reply.activity(backend, None, status, false);
                                } else {
                                    notice(&status);
                                }
                            }
                            compacting = matches!(state, AppServerCompaction::Waiting | AppServerCompaction::Started);
                        }
                        Usage(update) => {
                            usage.observe(update, || event.turn.usage_receipt(self.backend()));
                        }
                        Error { message, will_retry: false } => result.error = Some(message),
                        _ => {}
                    }
                }
                _ = async { interrupt.as_mut().unwrap().await }, if interrupt.is_some() => {
                    interrupt = None;
                }
                _ = tick.tick() => {
                    let now = Instant::now();
                    if self.stopping() {
                        interrupt_at.get_or_insert(now);
                    }
                    if let Some(at) = interrupt_at {
                        if now - at >= INTERRUPT_GRACE {
                            break;
                        }
                        if !interrupt_sent && terminal.is_none() && let Some(turn) = active.clone() {
                            interrupt_sent = true;
                            interrupt = Some(Box::pin(async move { server.interrupt_turn(&turn).await }));
                        }
                    }
                    if let Some((_, at)) = terminal {
                        let grace = if in_flight.is_some()
                            || (deferred.is_some() && (start_pending || reply.input_id.is_none()))
                        {
                            STEER_RECEIPT_GRACE
                        } else {
                            TERMINAL_GRACE
                        };
                        if now - at >= grace {
                            break;
                        }
                    } else if interrupt_at.is_none() && steer_enabled && !compacting
                        && reply.input_id.is_some()
                        && in_flight.is_none() && let Some(turn) = active.as_ref()
                    {
                        match self.begin_steer(server, turn, reply) {
                            Ok(pending) => in_flight = pending,
                            Err(error) => {
                                self.note_status(&format!("Could not prepare side note: {error}"));
                                steer_enabled = false;
                                result.defer_queue = true;
                            }
                        }
                    }
                }
            }
        }
        if let Some(pending) = in_flight {
            server.forget_steer(&pending.request);
            result.steer_checkpoint = Some(pending.preceding_reply);
        }
        if let Some(id) = &active {
            connection.seen_turns.insert(id.turn_id.clone());
        }
        if terminal.is_some()
            && let Some(id) = active
        {
            usage.finish_turn(|| id.usage_receipt(self.backend()));
        }
        connection.thread.usage_baseline = usage.previous;
        reply.flush_terminal_drafts();
        // A terminal start acknowledgement can be the only end-of-turn signal.
        result.terminal_status = notified_status.or(terminal.map(|(status, _)| status));
        if result.error.is_none() && result.terminal_status == Some(AppServerTurnStatus::Failed) {
            result.error = Some("The backend turn failed.".to_owned());
        }
        Ok(result)
    }
}
