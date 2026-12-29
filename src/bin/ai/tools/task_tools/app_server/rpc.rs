//! Line-delimited JSON-RPC over the pipes of an owned app-server process.

use std::{
    fmt, io,
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use rust_tools::commonw::{FastMap, FastSet};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{ChildStderr, ChildStdin, ChildStdout},
    sync::{mpsc, oneshot, watch},
    task::JoinHandle,
    time::timeout,
};

use super::super::{exec::process::ExecChildGuard, registry::lock_unpoisoned};
use super::confirmation::{ApprovalKind, decline_server_request, describe_file_changes};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;
const OUTBOUND_CAPACITY: usize = 64;
const NOTIFICATION_CAPACITY: usize = 4_096;
const SERVER_REQUEST_CAPACITY: usize = 32;
const MAX_APPROVAL_REQUEST_IDS: usize = 4_096;
const STDERR_TAIL_BYTES: usize = 16 * 1024;

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RpcFailure {
    pub(crate) code: i64,
    pub(crate) message: String,
    #[serde(default)]
    pub(crate) data: Value,
}

#[derive(Clone, Debug)]
pub(crate) enum AppServerError {
    Unsupported(String),
    Transport(String),
    Protocol(String),
    InvalidInput(String),
    InputRejected(String),
    Timeout(&'static str),
    Remote(RpcFailure),
}

impl fmt::Display for AppServerError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(message) => write!(output, "app-server unavailable: {message}"),
            Self::Transport(message) => write!(output, "app-server transport: {message}"),
            Self::Protocol(message) => write!(output, "app-server protocol: {message}"),
            Self::InvalidInput(message) => write!(output, "app-server input: {message}"),
            Self::InputRejected(message) => write!(output, "app-server rejected input: {message}"),
            Self::Timeout(method) => write!(output, "app-server request {method} timed out"),
            Self::Remote(error) => {
                write!(output, "app-server error {}: {}", error.code, error.message)
            }
        }
    }
}

impl std::error::Error for AppServerError {}

impl From<io::Error> for AppServerError {
    fn from(error: io::Error) -> Self {
        Self::Transport(error.to_string())
    }
}

pub(super) type Response = Result<Value, AppServerError>;

pub(super) struct ServerRequest {
    pub(super) id: Value,
    pub(super) method: String,
    pub(super) params: Value,
}

pub(super) struct PendingApproval {
    pub(super) request: ServerRequest,
    pub(super) kind: ApprovalKind,
    pub(super) file_changes: Option<String>,
    pub(super) cancelled: Arc<AtomicBool>,
}

pub(super) enum Notification {
    Event { method: String, params: Value },
    SteerResponse { id: u64, response: Response },
}

enum PendingResponse {
    Request {
        respond: oneshot::Sender<Response>,
        start_thread: Option<String>,
    },
    Steer,
}

struct State {
    pending: FastMap<u64, PendingResponse>,
    notifications: Option<mpsc::Sender<Notification>>,
    failure: Option<AppServerError>,
    approvals: Option<ApprovalScope>,
    retired_turns: FastMap<String, FastSet<String>>,
}

impl State {
    fn turn_is_retired(&self, thread: &str, turn: &str) -> bool {
        self.retired_turns
            .get(thread)
            .is_some_and(|turns| turns.contains(turn))
    }

    fn retire_turn(&mut self, thread: &str, turn: &str) {
        self.retired_turns
            .entry(thread.to_owned())
            .or_default()
            .insert(turn.to_owned());
    }

    fn close_approvals(&mut self) {
        if let Some(scope) = self.approvals.take()
            && let Some(turn) = scope.turn_id.as_deref()
        {
            self.retire_turn(&scope.thread_id, turn);
        }
    }
}

struct ApprovalScope {
    thread_id: Arc<str>,
    start_id: Option<u64>,
    turn_id: Option<String>,
    queue: mpsc::Sender<PendingApproval>,
    waiting_for_answer: watch::Sender<bool>,
    // Track IDs from arrival through settlement. Only prompts have cancellation tokens.
    requests: FastMap<Value, Option<Arc<AtomicBool>>>,
    unbound: Vec<(ServerRequest, ApprovalKind)>,
    legacy_calls: FastMap<String, ApprovalKind>,
    file_changes: FastMap<String, String>,
}

impl ApprovalScope {
    fn matches_thread(&self, thread_id: &str) -> bool {
        self.start_id.is_some() && self.thread_id.as_ref() == thread_id
    }

    fn cancel_request(&mut self, id: &Value) {
        self.unbound.retain(|(request, _)| &request.id != id);
        if let Some(cancelled) = self.requests.get_mut(id).and_then(Option::take) {
            cancelled.store(true, Ordering::Release);
            self.update_waiting();
        }
    }

    fn update_waiting(&self) {
        let waiting = self.requests.values().any(Option::is_some);
        self.waiting_for_answer.send_if_modified(|previous| {
            let changed = *previous != waiting;
            *previous = waiting;
            changed
        });
    }
}

impl Drop for ApprovalScope {
    fn drop(&mut self) {
        for cancelled in self.requests.values().flatten() {
            cancelled.store(true, Ordering::Release);
        }
    }
}

struct Shared {
    state: Mutex<State>,
    stderr_tail: Mutex<Vec<u8>>,
}

impl Shared {
    fn close(&self, error: AppServerError) {
        let mut state = lock_unpoisoned(&self.state);
        if state.failure.is_none() {
            state.failure = Some(error.clone());
            state.approvals.take();
            state.notifications.take();
            for (_, pending) in state.pending.drain() {
                if let PendingResponse::Request { respond, .. } = pending {
                    let _ = respond.send(Err(error.clone()));
                }
            }
        }
    }

    fn failure(&self) -> AppServerError {
        lock_unpoisoned(&self.state)
            .failure
            .clone()
            .unwrap_or_else(|| AppServerError::Transport("connection closed".into()))
    }
}

/// Response authority for a single turn on a single connection.
#[derive(Clone)]
pub(super) struct ApprovalHandler {
    shared: Arc<Shared>,
    outgoing: mpsc::Sender<Vec<u8>>,
    thread_id: Arc<str>,
}

impl ApprovalHandler {
    pub(super) fn close(&self) {
        let mut state = lock_unpoisoned(&self.shared.state);
        if state
            .approvals
            .as_ref()
            .is_some_and(|scope| Arc::ptr_eq(&scope.thread_id, &self.thread_id))
        {
            state.close_approvals();
        }
    }

    pub(super) fn respond(&self, approval: &PendingApproval, result: impl FnOnce() -> Value) {
        let sent = {
            let mut state = lock_unpoisoned(&self.shared.state);
            let Some(scope) = &mut state.approvals else {
                return;
            };
            let Some(pending) = scope.requests.get_mut(&approval.request.id) else {
                return;
            };
            if !pending
                .as_ref()
                .is_some_and(|pending| Arc::ptr_eq(pending, &approval.cancelled))
            {
                return;
            }
            pending.take();
            scope.update_waiting();
            send_server_response(&self.outgoing, &approval.request.id, Some(result()))
        };
        if let Err(error) = sent {
            self.shared.close(error);
        }
    }
}

pub(super) struct RpcNotifications {
    receiver: mpsc::Receiver<Notification>,
    shared: Arc<Shared>,
}

impl RpcNotifications {
    pub(super) async fn next(&mut self) -> Result<Notification, AppServerError> {
        self.receiver
            .recv()
            .await
            .ok_or_else(|| self.shared.failure())
    }
}

pub(super) struct RpcClient {
    child: ExecChildGuard,
    io_tasks: [JoinHandle<()>; 3],
    outgoing: mpsc::Sender<Vec<u8>>,
    next_id: AtomicU64,
    shared: Arc<Shared>,
}

impl RpcClient {
    pub(super) fn spawn(mut command: Command) -> Result<(Self, RpcNotifications), AppServerError> {
        let mut child = ExecChildGuard::spawn(&mut command, true)?;
        let stdin = ChildStdin::from_std(child.stdin.take().expect("piped stdin"))?;
        let stdout = ChildStdout::from_std(child.stdout.take().expect("piped stdout"))?;
        let stderr = ChildStderr::from_std(child.stderr.take().expect("piped stderr"))?;
        let (outgoing, writes) = mpsc::channel(OUTBOUND_CAPACITY);
        let (notifications, receiver) = mpsc::channel(NOTIFICATION_CAPACITY);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                pending: FastMap::default(),
                notifications: Some(notifications),
                failure: None,
                approvals: None,
                retired_turns: FastMap::default(),
            }),
            stderr_tail: Mutex::new(Vec::new()),
        });
        let io_tasks = [
            tokio::spawn(read_stdout(stdout, outgoing.clone(), shared.clone())),
            tokio::spawn(write_stdin(stdin, writes, shared.clone())),
            tokio::spawn(read_stderr(stderr, shared.clone())),
        ];
        Ok((
            Self {
                child,
                io_tasks,
                outgoing,
                next_id: AtomicU64::new(1),
                shared: shared.clone(),
            },
            RpcNotifications { receiver, shared },
        ))
    }

    pub(super) fn handle_approvals(
        &self,
        thread_id: &str,
    ) -> Result<(ApprovalHandler, mpsc::Receiver<PendingApproval>), AppServerError> {
        let mut state = lock_unpoisoned(&self.shared.state);
        if let Some(error) = &state.failure {
            return Err(error.clone());
        }
        if state.approvals.is_some() {
            return Err(AppServerError::InvalidInput(
                "an approval handler is already attached to this connection".into(),
            ));
        }
        let thread_id: Arc<str> = Arc::from(thread_id);
        let (queue, receiver) = mpsc::channel(SERVER_REQUEST_CAPACITY);
        state.approvals = Some(ApprovalScope {
            thread_id: thread_id.clone(),
            start_id: None,
            turn_id: None,
            queue,
            waiting_for_answer: watch::Sender::new(false),
            requests: FastMap::default(),
            unbound: Vec::new(),
            legacy_calls: FastMap::default(),
            file_changes: FastMap::default(),
        });
        Ok((
            ApprovalHandler {
                shared: self.shared.clone(),
                outgoing: self.outgoing.clone(),
                thread_id,
            },
            receiver,
        ))
    }

    /// A timeout or cancelled caller may have already sent the request.
    pub(super) async fn request(&self, method: &'static str, params: Value) -> Response {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (respond, response) = oneshot::channel();
        let start_thread = if method == "turn/start" {
            params["threadId"].as_str()
        } else {
            None
        };
        let approvals = {
            let mut state = lock_unpoisoned(&self.shared.state);
            if let Some(error) = &state.failure {
                return Err(error.clone());
            }
            let approvals = if let Some(thread) = start_thread
                && let Some(scope) = &mut state.approvals
                && scope.start_id.is_none()
                && thread == scope.thread_id.as_ref()
            {
                scope.start_id = Some(id);
                Some(scope.waiting_for_answer.subscribe())
            } else {
                None
            };
            state.pending.insert(
                id,
                PendingResponse::Request {
                    respond,
                    start_thread: start_thread.map(str::to_owned),
                },
            );
            approvals
        };
        let _pending = PendingRequest {
            shared: &self.shared,
            id,
        };
        let wait = async {
            self.send(json!({"id": id, "method": method, "params": params}))
                .await?;
            response
                .await
                .unwrap_or_else(|_| Err(self.shared.failure()))
        };
        if let Some(approvals) = approvals {
            return wait_for_start(wait, approvals, REQUEST_TIMEOUT).await;
        }
        timeout(REQUEST_TIMEOUT, wait)
            .await
            .map_err(|_| AppServerError::Timeout(method))?
    }

    /// Deliver steer acknowledgements in wire order with user items and prose.
    pub(super) fn request_steer(&self, params: Value) -> Result<u64, AppServerError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut state = lock_unpoisoned(&self.shared.state);
        if let Some(error) = &state.failure {
            return Err(error.clone());
        }
        self.outgoing
            .try_send(encode(
                &json!({"id": id, "method": "turn/steer", "params": params}),
            ))
            .map_err(|error| AppServerError::Transport(format!("cannot enqueue steer: {error}")))?;
        state.pending.insert(id, PendingResponse::Steer);
        Ok(id)
    }

    pub(super) fn forget_steer(&self, id: u64) {
        lock_unpoisoned(&self.shared.state).pending.remove(&id);
    }

    pub(super) async fn notify(&self, method: &'static str) -> Result<(), AppServerError> {
        timeout(REQUEST_TIMEOUT, self.send(json!({"method": method})))
            .await
            .map_err(|_| AppServerError::Timeout(method))?
    }

    async fn send(&self, value: Value) -> Result<(), AppServerError> {
        self.outgoing
            .send(encode(&value))
            .await
            .map_err(|_| self.shared.failure())
    }

    pub(super) fn stderr_tail(&self) -> String {
        String::from_utf8_lossy(&lock_unpoisoned(&self.shared.stderr_tail)).into_owned()
    }

    pub(super) async fn startup_stderr(&mut self) -> String {
        // Stdout can close before the independent stderr reader has run.
        let _ = timeout(Duration::from_millis(150), &mut self.io_tasks[2]).await;
        self.stderr_tail()
    }
}

impl Drop for RpcClient {
    fn drop(&mut self) {
        self.shared
            .close(AppServerError::Transport("connection closed".into()));
        for task in &self.io_tasks {
            task.abort();
        }
        // Stop the entire group while the unreaped child still reserves its PID.
        let _ = self.child.stop();
    }
}

/// A server can wait for approval before replying to turn/start. Resume the
/// RPC timeout after the answer while retaining a timeout for a stalled server.
async fn wait_for_start(
    response: impl Future<Output = Response>,
    mut approvals: watch::Receiver<bool>,
    wait: Duration,
) -> Response {
    tokio::pin!(response);
    loop {
        let awaiting_user = *approvals.borrow_and_update();
        tokio::select! {
            biased;
            result = &mut response => return result,
            changed = approvals.changed() => {
                if changed.is_err() {
                    return timeout(wait, response).await.map_err(|_| AppServerError::Timeout("turn/start"))?;
                }
            }
            _ = tokio::time::sleep(wait), if !awaiting_user => {
                return Err(AppServerError::Timeout("turn/start"));
            }
        }
    }
}

struct PendingRequest<'a> {
    shared: &'a Shared,
    id: u64,
}

impl Drop for PendingRequest<'_> {
    fn drop(&mut self) {
        lock_unpoisoned(&self.shared.state).pending.remove(&self.id);
    }
}

fn encode(value: &Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(value).expect("a JSON value is serializable");
    bytes.push(b'\n');
    bytes
}

async fn write_stdin(
    mut stdin: ChildStdin,
    mut writes: mpsc::Receiver<Vec<u8>>,
    shared: Arc<Shared>,
) {
    while let Some(bytes) = writes.recv().await {
        if let Err(error) = stdin.write_all(&bytes).await {
            shared.close(error.into());
            return;
        }
    }
}

async fn read_stderr(mut stderr: ChildStderr, shared: Arc<Shared>) {
    let mut buffer = [0; 4096];
    while let Ok(size @ 1..) = stderr.read(&mut buffer).await {
        let mut tail = lock_unpoisoned(&shared.stderr_tail);
        let excess = (tail.len() + size).saturating_sub(STDERR_TAIL_BYTES);
        tail.drain(..excess);
        tail.extend_from_slice(&buffer[..size]);
    }
}

async fn read_stdout(stdout: ChildStdout, outgoing: mpsc::Sender<Vec<u8>>, shared: Arc<Shared>) {
    let mut reader = BufReader::new(stdout);
    let mut line = Vec::new();
    let error = loop {
        line.clear();
        match (&mut reader)
            .take((MAX_MESSAGE_BYTES + 1) as u64)
            .read_until(b'\n', &mut line)
            .await
        {
            Ok(0) => break AppServerError::Transport("stdout closed".into()),
            Ok(size) if size > MAX_MESSAGE_BYTES => {
                break AppServerError::Protocol("stdout message exceeded the size limit".into());
            }
            Ok(_) => {}
            Err(error) => break error.into(),
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let message = match serde_json::from_slice(&line) {
            Ok(message) => message,
            Err(error) => {
                break AppServerError::Protocol(format!("invalid JSON on stdout: {error}"));
            }
        };
        if let Err(error) = dispatch(message, &outgoing, &shared) {
            break error;
        }
    };
    shared.close(error);
}

fn dispatch(
    message: Value,
    outgoing: &mpsc::Sender<Vec<u8>>,
    shared: &Shared,
) -> Result<(), AppServerError> {
    let Value::Object(mut message) = message else {
        return Err(AppServerError::Protocol(
            "expected a JSON-RPC object".into(),
        ));
    };
    let id = message.remove("id");
    if let Some(id) = &id
        && !(id.is_string() || id.is_i64() || id.is_u64())
    {
        return Err(AppServerError::Protocol("invalid JSON-RPC id".into()));
    }
    if let Some(method) = message.remove("method") {
        let Value::String(method) = method else {
            return Err(AppServerError::Protocol("invalid JSON-RPC method".into()));
        };
        let params = message.remove("params").unwrap_or(Value::Null);
        let mut state = lock_unpoisoned(&shared.state);
        if let Some(id) = id {
            dispatch_server_request(ServerRequest { id, method, params }, &mut state, outgoing)?;
        } else {
            observe_notification(&mut state, &method, &params, outgoing)?;
            enqueue_notification(&state, Notification::Event { method, params })?;
        }
        return Ok(());
    }
    let id = id.ok_or_else(|| AppServerError::Protocol("response is missing its id".into()))?;
    let response = match (message.remove("result"), message.remove("error")) {
        (Some(result), None) => Ok(result),
        (None, Some(error)) => Err(AppServerError::Remote(
            serde_json::from_value(error)
                .map_err(|_| AppServerError::Protocol("invalid JSON-RPC error object".into()))?,
        )),
        _ => {
            return Err(AppServerError::Protocol(
                "expected a JSON-RPC result or error".into(),
            ));
        }
    };
    if let Some(id) = id.as_u64() {
        let mut state = lock_unpoisoned(&shared.state);
        match state.pending.remove(&id) {
            Some(PendingResponse::Request {
                respond,
                start_thread,
            }) => {
                if let Some(thread) = start_thread {
                    settle_approval_start(&mut state, id, &thread, &response, outgoing)?;
                }
                let _ = respond.send(response);
            }
            Some(PendingResponse::Steer) => {
                enqueue_notification(&state, Notification::SteerResponse { id, response })?;
            }
            None => {}
        }
    }
    Ok(())
}

fn dispatch_server_request(
    request: ServerRequest,
    state: &mut State,
    outgoing: &mpsc::Sender<Vec<u8>>,
) -> Result<(), AppServerError> {
    let Some(kind) = ApprovalKind::from_method(&request.method) else {
        return send_server_response(
            outgoing,
            &request.id,
            decline_server_request(&request.method),
        );
    };
    let (thread_id, turn_id) = kind.request_turn(&request.params);
    let Some(thread) = thread_id else {
        return send_server_response(outgoing, &request.id, Some(kind.decline()));
    };
    if turn_id.is_some_and(|turn| state.turn_is_retired(thread, turn)) {
        return send_server_response(outgoing, &request.id, Some(kind.decline()));
    }
    let Some(scope) = state
        .approvals
        .as_mut()
        .filter(|scope| scope.matches_thread(thread))
    else {
        return send_server_response(outgoing, &request.id, Some(kind.decline()));
    };
    if scope.requests.contains_key(&request.id) {
        return Ok(());
    }
    // At capacity, decline new IDs until the approval scope closes.
    if scope.requests.len() >= MAX_APPROVAL_REQUEST_IDS {
        return send_server_response(outgoing, &request.id, Some(kind.decline()));
    }
    scope.requests.insert(request.id.clone(), None);
    if scope.turn_id.is_none() && turn_id.is_some() && scope.unbound.len() < SERVER_REQUEST_CAPACITY
    {
        // A server request can precede turn/started. Only a start frame can bind the scope.
        scope.unbound.push((request, kind));
        return Ok(());
    }
    route_approval(scope, request, kind, outgoing)
}

fn route_approval(
    scope: &mut ApprovalScope,
    request: ServerRequest,
    kind: ApprovalKind,
    outgoing: &mpsc::Sender<Vec<u8>>,
) -> Result<(), AppServerError> {
    let (_, turn_id) = kind.request_turn(&request.params);
    let matches_turn = match turn_id {
        Some(turn) => scope.turn_id.as_deref() == Some(turn),
        // The legacy schemas carry a call ID and no turn ID.
        None => request.params["callId"]
            .as_str()
            .is_some_and(|id| scope.legacy_calls.get(id) == Some(&kind)),
    };
    if !matches_turn {
        return send_server_response(outgoing, &request.id, Some(kind.decline()));
    }
    let file_changes = if kind == ApprovalKind::FileChange {
        request.params["itemId"]
            .as_str()
            .and_then(|id| scope.file_changes.remove(id))
    } else {
        None
    };
    let id = request.id.clone();
    let cancelled = Arc::new(AtomicBool::new(false));
    let approval = PendingApproval {
        request,
        kind,
        file_changes,
        cancelled: cancelled.clone(),
    };
    if scope.queue.try_send(approval).is_ok() {
        scope.requests.insert(id, Some(cancelled));
        scope.update_waiting();
        return Ok(());
    }
    send_server_response(outgoing, &id, Some(kind.decline()))
}

fn send_server_response(
    outgoing: &mpsc::Sender<Vec<u8>>,
    id: &Value,
    result: Option<Value>,
) -> Result<(), AppServerError> {
    let response = match result {
        Some(result) => json!({"id": id, "result": result}),
        None => {
            json!({"id": id, "error": {"code": -32601, "message": "No handler for this server request"}})
        }
    };
    outgoing
        .try_send(encode(&response))
        .map_err(|_| AppServerError::Transport("could not send a reply to the server".into()))
}

fn settle_approval_start(
    state: &mut State,
    id: u64,
    thread: &str,
    response: &Response,
    outgoing: &mpsc::Sender<Vec<u8>>,
) -> Result<(), AppServerError> {
    if let Ok(result) = response
        && let Some(turn) = result["turn"]["id"]
            .as_str()
            .filter(|turn| !turn.is_empty())
    {
        if terminal_turn(&result["turn"]) {
            state.retire_turn(thread, turn);
        } else if result["turn"]["status"] == "inProgress"
            && state
                .approvals
                .as_ref()
                .is_some_and(|scope| scope.start_id == Some(id))
            && !state.turn_is_retired(thread, turn)
        {
            return bind_approval_turn(state, turn, outgoing);
        }
    }
    if state
        .approvals
        .as_ref()
        .is_some_and(|scope| scope.start_id == Some(id))
    {
        state.close_approvals();
    }
    Ok(())
}

fn bind_approval_turn(
    state: &mut State,
    turn: &str,
    outgoing: &mpsc::Sender<Vec<u8>>,
) -> Result<(), AppServerError> {
    let scope = state.approvals.as_mut().expect("matched approval scope");
    if let Some(bound) = &scope.turn_id {
        if bound != turn {
            state.close_approvals();
        }
        return Ok(());
    }
    scope.turn_id = Some(turn.to_owned());
    for (request, kind) in std::mem::take(&mut scope.unbound) {
        route_approval(scope, request, kind, outgoing)?;
    }
    Ok(())
}

fn terminal_turn(turn: &Value) -> bool {
    matches!(
        turn["status"].as_str(),
        Some("completed" | "failed" | "interrupted")
    )
}

fn observe_notification(
    state: &mut State,
    method: &str,
    params: &Value,
    outgoing: &mpsc::Sender<Vec<u8>>,
) -> Result<(), AppServerError> {
    let Some(thread_id) = params["threadId"].as_str() else {
        return Ok(());
    };
    if method == "turn/completed"
        && terminal_turn(&params["turn"])
        && let Some(turn_id) = params["turn"]["id"].as_str()
    {
        state.retire_turn(thread_id, turn_id);
        if state.approvals.as_ref().is_some_and(|scope| {
            scope.matches_thread(thread_id) && scope.turn_id.as_deref() == Some(turn_id)
        }) {
            state.close_approvals();
        }
        return Ok(());
    }
    let Some(scope) = state
        .approvals
        .as_mut()
        .filter(|scope| scope.matches_thread(thread_id))
    else {
        return Ok(());
    };
    match method {
        "serverRequest/resolved" => scope.cancel_request(&params["requestId"]),
        "turn/started" if params["turn"]["status"] == "inProgress" => {
            if let Some(turn_id) = params["turn"]["id"]
                .as_str()
                .filter(|turn| !turn.is_empty())
                && !state.turn_is_retired(thread_id, turn_id)
            {
                bind_approval_turn(state, turn_id, outgoing)?;
            }
        }
        "item/started" => {
            if let Some(turn_id) = params["turnId"].as_str()
                && scope.turn_id.as_deref() == Some(turn_id)
                && let Some(item_id) = params["item"]["id"].as_str()
            {
                match params["item"]["type"].as_str() {
                    Some("commandExecution") => {
                        scope
                            .legacy_calls
                            .insert(item_id.to_owned(), ApprovalKind::LegacyCommand);
                    }
                    Some("fileChange") => {
                        scope
                            .legacy_calls
                            .insert(item_id.to_owned(), ApprovalKind::LegacyFileChange);
                        if let Some(changes) = describe_file_changes(&params["item"]["changes"]) {
                            scope.file_changes.insert(item_id.to_owned(), changes);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn enqueue_notification(state: &State, event: Notification) -> Result<(), AppServerError> {
    if let Some(notifications) = &state.notifications
        && let Err(mpsc::error::TrySendError::Full(_)) = notifications.try_send(event)
    {
        return Err(AppServerError::Transport(
            "notification queue is full".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_server_approval_deduplicates_requests_resolved_before_turn_binding() {
        let (queue, mut approvals) = mpsc::channel(SERVER_REQUEST_CAPACITY);
        let (outgoing, mut replies) = mpsc::channel(OUTBOUND_CAPACITY);
        let mut state = State {
            pending: FastMap::default(),
            notifications: None,
            failure: None,
            approvals: Some(ApprovalScope {
                thread_id: Arc::from("thread"),
                start_id: Some(1),
                turn_id: None,
                queue,
                waiting_for_answer: watch::Sender::new(false),
                requests: FastMap::default(),
                unbound: Vec::new(),
                legacy_calls: FastMap::default(),
                file_changes: FastMap::default(),
            }),
            retired_turns: FastMap::default(),
        };
        let request = |id: &str| ServerRequest {
            id: json!(id),
            method: "item/commandExecution/requestApproval".into(),
            params: json!({"threadId": "thread", "turnId": "turn", "itemId": id}),
        };

        state.retire_turn("thread", "retired");
        let mut stale = request("fresh");
        stale.params["turnId"] = json!("retired");
        dispatch_server_request(stale, &mut state, &outgoing).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&replies.try_recv().unwrap()).unwrap(),
            json!({"id": "fresh", "result": {"decision": "decline"}})
        );

        dispatch_server_request(request("resolved"), &mut state, &outgoing).unwrap();
        observe_notification(
            &mut state,
            "serverRequest/resolved",
            &json!({"threadId": "thread", "requestId": "resolved"}),
            &outgoing,
        )
        .unwrap();
        dispatch_server_request(request("resolved"), &mut state, &outgoing).unwrap();
        observe_notification(
            &mut state,
            "turn/started",
            &json!({"threadId": "thread", "turn": {"id": "turn", "status": "inProgress"}}),
            &outgoing,
        )
        .unwrap();
        dispatch_server_request(request("resolved"), &mut state, &outgoing).unwrap();
        dispatch_server_request(request("fresh"), &mut state, &outgoing).unwrap();

        assert_eq!(approvals.try_recv().unwrap().request.id, "fresh");
        assert!(matches!(
            approvals.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        assert!(matches!(
            replies.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    #[tokio::test]
    async fn app_server_approval_suspends_turn_start_timeout_until_answered() {
        let (pending, approvals) = watch::channel(true);
        let response = wait_for_start(std::future::pending(), approvals, Duration::from_millis(20));
        tokio::pin!(response);
        assert!(
            timeout(Duration::from_millis(60), &mut response)
                .await
                .is_err()
        );
        pending.send(false).unwrap();
        assert!(matches!(
            timeout(Duration::from_secs(1), response).await,
            Ok(Err(AppServerError::Timeout("turn/start")))
        ));
    }
}
