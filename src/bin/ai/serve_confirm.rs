//! Remote confirmation and text input for serve turn children.
//!
//! A serve turn child has no terminal. When a tool needs explicit confirmation
//! or a free-text answer, the child publishes a request frame on the serve live
//! FIFO. The daemon relays it to the client and writes one answer line into the
//! child's stdin, which this module reads.
//!
//! Frame payloads are JSON: `{"id":<u64>,"prompt":"..."}` for the request and
//! `{"id":<u64>}` for the resolution. The stdin line carries the request id
//! and an answer (`yes`, `no`, input text, or null on cancellation).
//! The id prevents a late answer to a canceled request from deciding a later one.

use std::io::BufRead;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::ai::{
    background::{self, ServeLiveKind},
    confirmation::WORKER_CONFIRMATION_TIMEOUT,
};

/// Confirmation requests issued by this process, monotonic per turn child.
static NEXT_CONFIRM_ID: AtomicU64 = AtomicU64::new(1);

#[derive(serde::Deserialize, serde::Serialize)]
pub(in crate::ai) struct ServeAnswer {
    pub(in crate::ai) id: u64,
    pub(in crate::ai) answer: Option<String>,
}

// The process reader owns stdin independently of any pending question.
static ANSWERS: OnceLock<Option<Arc<AnswerChannel>>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_ANSWERS: std::cell::RefCell<Option<(Arc<AnswerChannel>, Duration)>> =
        const { std::cell::RefCell::new(None) };
    static TEST_PUBLISHER: std::cell::RefCell<Option<TestPublisher>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
type TestPublisher = Arc<dyn Fn(ServeLiveKind, &str) -> bool + Send + Sync>;

const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Starting budget for the prompt text inside one frame's payload.
const MAX_PROMPT_BYTES: usize = 1500;

/// Ceiling for the whole payload. The publisher splits an oversized payload
/// into fragments of the same kind, which a reader cannot reassemble into one
/// `{"id","prompt"}` object, so the question must fit in a single frame.
const MAX_PAYLOAD_BYTES: usize = background::MAX_SERVE_FRAME_BYTES - 64;

/// Marker that turns an ordinary input question into a phone-action request.
/// The client strips it, runs the action through the Android bridge, and
/// answers with one JSON line; the child reads that line as the tool result.
pub(crate) const NATIVE_PREFIX: &str = "@@aserve-native ";

/// Whether this turn child should route confirmation prompts to the serve
/// client instead of the local terminal. False in every non-serve process.
pub(crate) fn active() -> bool {
    #[cfg(test)]
    if TEST_ANSWERS.with(|answers| answers.borrow().is_some()) {
        return true;
    }
    background::serve_confirm_channel()
}

/// Capture the owning Serve child's answer channel before moving an ask to a worker.
#[derive(Clone)]
pub(super) struct ConfirmationChannel {
    answers: Arc<AnswerChannel>,
    worker_timeout: Duration,
    #[cfg(test)]
    publisher: Option<TestPublisher>,
}

impl ConfirmationChannel {
    pub(super) fn current() -> Option<Self> {
        let worker_timeout = WORKER_CONFIRMATION_TIMEOUT;
        #[cfg(test)]
        let worker_timeout = TEST_ANSWERS.with(|answers| {
            answers
                .borrow()
                .as_ref()
                .map_or(worker_timeout, |(_, timeout)| *timeout)
        });
        Some(Self {
            answers: answer_channel()?,
            worker_timeout,
            #[cfg(test)]
            publisher: TEST_PUBLISHER.with(|publisher| publisher.borrow().clone()),
        })
    }

    pub(super) fn ask(
        &self,
        prompt: &str,
        worker: bool,
        cancelled: impl Fn() -> bool,
    ) -> Option<bool> {
        let wait = ConfirmationWait {
            cancelled: &cancelled,
            deadline: worker.then(|| Instant::now() + self.worker_timeout),
        };
        parse_confirmation(self.answers.exchange(
            prompt,
            ServeLiveKind::ConfirmRequest,
            ServeLiveKind::ConfirmDone,
            Some(&wait),
            |kind, text| {
                #[cfg(test)]
                if let Some(publish) = &self.publisher {
                    return publish(kind, text);
                }
                background::publish_serve_prompt_frame(kind, text)
            },
        ))
    }
}

struct ConfirmationWait<'a> {
    cancelled: &'a dyn Fn() -> bool,
    deadline: Option<Instant>,
}

impl ConfirmationWait<'_> {
    fn interrupted(&self) -> bool {
        (self.cancelled)()
            || self
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
    }

    fn interval(&self) -> Duration {
        self.deadline.map_or(CANCEL_POLL_INTERVAL, |deadline| {
            CANCEL_POLL_INTERVAL.min(deadline.saturating_duration_since(Instant::now()))
        })
    }
}

/// Ask the Android client to perform one phone action, blocking until it
/// answers. The response is a single-line JSON object (`{"ok":bool,...}`), so
/// it can travel through the same stdin channel as a free-text answer.
pub(crate) fn native(request: &serde_json::Value) -> Option<String> {
    if !active() {
        return None;
    }
    let prompt = format!("{NATIVE_PREFIX}{request}");
    if prompt.len() > MAX_PAYLOAD_BYTES {
        return None;
    }
    answer_channel()?.exchange(
        &prompt,
        ServeLiveKind::InputRequest,
        ServeLiveKind::InputDone,
        None,
        background::publish_serve_prompt_frame,
    )
}

fn answer_channel() -> Option<Arc<AnswerChannel>> {
    #[cfg(test)]
    if let Some(channel) = TEST_ANSWERS.with(|answers| {
        answers
            .borrow()
            .as_ref()
            .map(|(channel, _)| channel.clone())
    }) {
        return Some(channel);
    }
    if !active() {
        return None;
    }
    ANSWERS
        .get_or_init(|| {
            let channel = Arc::new(AnswerChannel::default());
            let reader = channel.clone();
            std::thread::Builder::new()
                .name("serve-answers".into())
                .spawn(move || {
                    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                        if let Ok(answer) = serde_json::from_str(&line) {
                            reader.deliver(answer);
                        }
                    }
                    reader.close();
                })
                .ok()?;
            Some(channel)
        })
        .clone()
}

#[derive(Default)]
struct AnswerChannel {
    state: Mutex<AnswerState>,
    changed: Condvar,
}

#[derive(Default)]
struct AnswerState {
    question: Option<u64>,
    answer: Option<ServeAnswer>,
    closed: bool,
}

impl AnswerChannel {
    fn lock(&self) -> MutexGuard<'_, AnswerState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn deliver(&self, answer: ServeAnswer) {
        let mut state = self.lock();
        if !state.closed && state.question == Some(answer.id) && state.answer.is_none() {
            state.answer = Some(answer);
            self.changed.notify_all();
        }
    }

    fn close(&self) {
        self.lock().closed = true;
        self.changed.notify_all();
    }

    fn wait<'a>(
        &self,
        state: MutexGuard<'a, AnswerState>,
        confirmation: Option<&ConfirmationWait<'_>>,
    ) -> MutexGuard<'a, AnswerState> {
        if let Some(confirmation) = confirmation {
            self.changed
                .wait_timeout(state, confirmation.interval())
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0
        } else {
            self.changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }
    }

    fn exchange(
        &self,
        prompt: &str,
        request_kind: ServeLiveKind,
        done_kind: ServeLiveKind,
        confirmation: Option<&ConfirmationWait<'_>>,
        publish: impl Fn(ServeLiveKind, &str) -> bool,
    ) -> Option<String> {
        let interrupted = || confirmation.is_some_and(ConfirmationWait::interrupted);
        let mut state = self.lock();
        while state.question.is_some() && !state.closed && !interrupted() {
            state = self.wait(state, confirmation);
        }
        if state.closed || interrupted() {
            return None;
        }
        let id = NEXT_CONFIRM_ID.fetch_add(1, Ordering::Relaxed);
        let payload = match request_kind {
            ServeLiveKind::InputRequest => {
                serde_json::json!({ "id": id, "prompt": prompt }).to_string()
            }
            _ => request_payload(id, prompt),
        };
        if payload.len() > MAX_PAYLOAD_BYTES {
            return None;
        }
        if !publish(request_kind, &payload) {
            eprintln!("[serve] Could not publish the user prompt.");
            return None;
        }
        state.question = Some(id);
        let answer = loop {
            if interrupted() || state.closed {
                break None;
            }
            if let Some(reply) = state.answer.take() {
                break reply.answer;
            }
            state = self.wait(state, confirmation);
        };
        if !publish(done_kind, &serde_json::json!({ "id": id }).to_string()) {
            eprintln!("[serve] Could not publish that the user prompt closed.");
        }
        state.question = None;
        state.answer = None;
        self.changed.notify_all();
        answer
    }
}

fn parse_confirmation(answer: Option<String>) -> Option<bool> {
    match answer.as_deref() {
        Some("yes") => Some(true),
        Some("no") => Some(false),
        _ => None,
    }
}

/// Build the request payload, shrinking the prompt until the whole JSON fits
/// one frame. JSON escaping can expand a byte sixfold (control characters), so
/// a byte budget on the raw text is only a starting estimate.
fn request_payload(id: u64, prompt: &str) -> String {
    let mut budget = MAX_PROMPT_BYTES;
    loop {
        let payload = serde_json::json!({
            "id": id,
            "prompt": clamp_prompt(prompt, budget),
        })
        .to_string();
        if payload.len() <= MAX_PAYLOAD_BYTES || budget == 0 {
            return payload;
        }
        budget /= 2;
    }
}

/// Approval details must fit without using the native prompt truncation path.
pub(super) fn fits_confirmation_frame(prompt: &str) -> bool {
    prompt.len() <= MAX_PROMPT_BYTES
        && serde_json::json!({"id": u64::MAX, "prompt": prompt})
            .to_string()
            .len()
            <= MAX_PAYLOAD_BYTES
}

/// Truncate `text` to `budget` bytes on a char boundary.
fn clamp_prompt(text: &str, budget: usize) -> &str {
    if text.len() <= budget {
        return text;
    }
    let mut end = budget;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
pub(crate) struct TestConfirmationChannel {
    answers: Arc<AnswerChannel>,
    pub(crate) frames: tokio::sync::mpsc::UnboundedReceiver<(ServeLiveKind, String)>,
}

#[cfg(test)]
impl TestConfirmationChannel {
    pub(crate) fn reply(&self, id: u64, answer: Option<&str>) {
        self.answers.deliver(ServeAnswer {
            id,
            answer: answer.map(str::to_owned),
        });
    }

    pub(crate) fn close(&self) {
        self.answers.close();
    }
}

#[cfg(test)]
pub(crate) fn with_test_confirmation_channel<T>(
    test: impl FnOnce(TestConfirmationChannel) -> T,
) -> T {
    struct Reset;

    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_ANSWERS.with(|slot| *slot.borrow_mut() = None);
            TEST_PUBLISHER.with(|slot| *slot.borrow_mut() = None);
        }
    }

    let answers = Arc::new(AnswerChannel::default());
    let (publish, frames) = tokio::sync::mpsc::unbounded_channel();
    TEST_ANSWERS.with(|slot| {
        assert!(slot.borrow().is_none());
        *slot.borrow_mut() = Some((answers.clone(), WORKER_CONFIRMATION_TIMEOUT));
    });
    TEST_PUBLISHER.with(|slot| {
        *slot.borrow_mut() = Some(Arc::new(move |kind, text| {
            publish.send((kind, text.to_owned())).is_ok()
        }));
    });
    let _reset = Reset;
    test(TestConfirmationChannel { answers, frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ai::driver::runtime_ctx;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc::{self, Sender};
    use std::thread;

    fn test_exchange(
        answers: &AnswerChannel,
        frames: &Sender<(u8, u64)>,
        cancel: &AtomicBool,
        timeout: Duration,
    ) -> Option<bool> {
        let wait = ConfirmationWait {
            cancelled: &|| cancel.load(Ordering::Acquire),
            deadline: Some(Instant::now() + timeout),
        };
        parse_confirmation(answers.exchange(
            "Allow tool?",
            ServeLiveKind::ConfirmRequest,
            ServeLiveKind::ConfirmDone,
            Some(&wait),
            |kind, payload| {
                let payload: serde_json::Value = serde_json::from_str(payload).unwrap();
                frames
                    .send((kind as u8, payload["id"].as_u64().unwrap()))
                    .is_ok()
            },
        ))
    }

    #[test]
    fn duplicate_confirmation_answer_keeps_the_first_verdict() {
        let answers = AnswerChannel::default();
        answers.lock().question = Some(1);
        for answer in ["no", "yes"] {
            answers.deliver(ServeAnswer {
                id: 1,
                answer: Some(answer.to_owned()),
            });
        }
        assert_eq!(
            answers.lock().answer.as_ref().unwrap().answer.as_deref(),
            Some("no")
        );
    }

    #[cfg(unix)]
    #[test]
    fn serve_confirmation_fails_immediately_when_fifo_cannot_publish() {
        use std::{
            ffi::CString,
            fs::OpenOptions,
            io::{ErrorKind, Write},
            os::unix::{ffi::OsStrExt, fs::OpenOptionsExt},
            process::{Command, Stdio},
        };

        const CHILD: &str = "A_TEST_CONFIRMATION_FIFO_CHILD";
        if std::env::var_os(CHILD).is_some() {
            background::open_serve_live_fifo_from_env();
            background::mark_serve_child_from_env();
            let channel = ConfirmationChannel::current().expect("Serve confirmation channel");
            assert_eq!(channel.ask("Allow tool?", false, || false), None);
            let state = channel.answers.lock();
            assert!(state.question.is_none());
            assert!(!state.closed, "the answer pipe is still open");
            return;
        }

        let root =
            std::env::temp_dir().join(format!("a-confirmation-fifo-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let fifo = root.join("live");
        let path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: path points to a NUL-terminated path in the test directory.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        for fill_fifo in [false, true] {
            let _reader = fill_fifo.then(|| {
                let reader = OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&fifo)
                    .unwrap();
                let mut writer = OpenOptions::new()
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&fifo)
                    .unwrap();
                // One-byte writes leave no capacity for an atomic request.
                loop {
                    match writer.write(b"x") {
                        Ok(1) => {}
                        Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                        result => panic!("unexpected FIFO write result: {result:?}"),
                    }
                }
                reader
            });
            let module = module_path!().split_once("::").unwrap().1;
            let mut child = Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg(format!(
                    "{module}::serve_confirmation_fails_immediately_when_fifo_cannot_publish"
                ))
                .arg("--nocapture")
                .env(CHILD, "1")
                .env(background::SERVE_LIVE_FIFO_ENV, &fifo)
                .env(background::SERVE_CONFIRM_ENV, "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let _stdin = child.stdin.take().unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while child.try_wait().unwrap().is_none() {
                if Instant::now() >= deadline {
                    child.kill().unwrap();
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success(), "{output:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("Could not publish the user prompt")
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn permission_confirmation_timeout_releases_channel_and_ignores_late_reply() {
        let answers = AnswerChannel::default();
        let (publish, frames) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        assert_eq!(
            test_exchange(&answers, &publish, &cancel, Duration::from_millis(20)),
            None
        );
        let (kind, expired) = frames.try_recv().unwrap();
        assert_eq!(kind, ServeLiveKind::ConfirmRequest as u8);
        assert_eq!(
            frames.try_recv().unwrap(),
            (ServeLiveKind::ConfirmDone as u8, expired)
        );

        thread::scope(|scope| {
            let worker =
                scope.spawn(|| test_exchange(&answers, &publish, &cancel, Duration::from_secs(2)));
            let (_, id) = frames.recv_timeout(Duration::from_secs(1)).unwrap();
            assert_ne!(expired, id);
            answers.deliver(ServeAnswer {
                id: expired,
                answer: Some("yes".into()),
            });
            answers.deliver(ServeAnswer {
                id,
                answer: Some("no".into()),
            });
            assert_eq!(worker.join().unwrap(), Some(false));
        });
    }

    #[test]
    fn permission_confirmation_cancel_while_queued_does_not_publish() {
        let answers = AnswerChannel::default();
        answers.lock().question = Some(u64::MAX);
        let (publish, frames) = mpsc::channel();
        let cancel = AtomicBool::new(false);

        thread::scope(|scope| {
            let worker =
                scope.spawn(|| test_exchange(&answers, &publish, &cancel, Duration::from_secs(2)));
            cancel.store(true, Ordering::Release);
            assert_eq!(worker.join().unwrap(), None);
        });
        assert!(frames.try_recv().is_err());
        assert_eq!(answers.lock().question, Some(u64::MAX));
    }

    #[test]
    fn permission_confirmation_worker_cancel_releases_channel_and_stop_delivers_eof() {
        let answers = AnswerChannel::default();
        let (publish, frames) = mpsc::channel();
        let cancel = AtomicBool::new(false);

        thread::scope(|scope| {
            // The production tool round drives the port with this synchronous executor.
            let worker = scope.spawn(|| {
                futures_executor::block_on(async {
                    test_exchange(&answers, &publish, &cancel, Duration::from_secs(2))
                })
            });
            let (_, first) = frames.recv_timeout(Duration::from_secs(1)).unwrap();
            cancel.store(true, Ordering::Release);
            assert_eq!(
                frames.recv_timeout(Duration::from_secs(1)).unwrap(),
                (ServeLiveKind::ConfirmDone as u8, first)
            );
            assert_eq!(worker.join().unwrap(), None);

            cancel.store(false, Ordering::Release);
            let next =
                scope.spawn(|| test_exchange(&answers, &publish, &cancel, Duration::from_secs(2)));
            let (kind, id) = frames.recv_timeout(Duration::from_secs(1)).unwrap();
            assert_eq!(kind, ServeLiveKind::ConfirmRequest as u8);
            assert_ne!(first, id);
            answers.close();
            assert_eq!(
                frames.recv_timeout(Duration::from_secs(1)).unwrap(),
                (ServeLiveKind::ConfirmDone as u8, id)
            );
            assert_eq!(next.join().unwrap(), None);
        });
    }

    #[test]
    fn git_confirmation_cancel_timeout_and_stop_release_the_sync_command() {
        use crate::ai::{mcp::McpClient, tools::command_tools::execute_command};

        for cause in ["cancel", "timeout", "shutdown", "stop"] {
            let answers = Arc::new(AnswerChannel::default());
            let cancel = Arc::new(AtomicBool::new(false));
            let shutdown = Arc::new(AtomicBool::new(false));
            let (done, result) = mpsc::channel();
            thread::scope(|scope| {
                let worker_answers = answers.clone();
                let worker_cancel = cancel.clone();
                let worker_shutdown = shutdown.clone();
                let worker = scope.spawn(move || {
                    let timeout = if cause == "timeout" {
                        Duration::from_millis(100)
                    } else {
                        Duration::from_secs(10)
                    };
                    TEST_ANSWERS.with(|slot| *slot.borrow_mut() = Some((worker_answers, timeout)));
                    let mut app = crate::ai::tests::test_app_with_cancel_stream(worker_cancel);
                    app.shutdown = worker_shutdown;
                    let context = runtime_ctx::DriverContext::new(
                        app,
                        Arc::new(Mutex::new(McpClient::new())),
                        Arc::new(Vec::new()),
                        Arc::new(Vec::new()),
                    );
                    let exchange = background::capture_serve_frames(|| {
                        background::with_serve_live_streaming_for_test(true, || {
                            runtime_ctx::DRIVER_CTX.sync_scope(context, || {
                                runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
                                    futures_executor::block_on(async {
                                        execute_command(&serde_json::json!({
                                            "command": "git commit -m 'fixture approval'"
                                        }))
                                    })
                                })
                            })
                        })
                    });
                    done.send(exchange).unwrap();
                });
                if cause != "timeout" {
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while answers.lock().question.is_none() && Instant::now() < deadline {
                        thread::sleep(Duration::from_millis(2));
                    }
                    if answers.lock().question.is_none() {
                        answers.close();
                        panic!("Git question did not open for {cause}");
                    }
                    match cause {
                        "stop" => answers.close(),
                        "shutdown" => shutdown.store(true, Ordering::Release),
                        _ => cancel.store(true, Ordering::Release),
                    }
                }
                let exchange = result.recv_timeout(Duration::from_secs(2));
                answers.close();
                worker.join().unwrap();
                let (result, frames) = exchange.expect("the Git command stopped waiting");
                assert_eq!(
                    result.unwrap_err(),
                    "git commit canceled by user (Ctrl+C)",
                    "{cause}"
                );
                let [
                    (ServeLiveKind::ConfirmRequest, request),
                    (ServeLiveKind::ConfirmDone, done),
                ] = frames.as_slice()
                else {
                    panic!("expected a Git confirmation and its close frame")
                };
                let request: serde_json::Value = serde_json::from_str(request).unwrap();
                let done: serde_json::Value = serde_json::from_str(done).unwrap();
                assert!(
                    request["prompt"]
                        .as_str()
                        .unwrap()
                        .contains("Confirm git commit")
                );
                assert_eq!(request["id"], done["id"]);
                assert!(answers.lock().question.is_none());
            });
        }
    }

    /// A prompt full of control characters still yields one frame's worth of
    /// JSON: a larger payload would be published as fragments the daemon
    /// cannot reassemble, leaving the question unanswerable while this process
    /// waits on stdin.
    #[test]
    fn request_payload_always_fits_one_frame() {
        let heavy = "\u{1}".repeat(20_000);
        let payload = request_payload(7, &heavy);
        assert!(
            payload.len() <= MAX_PAYLOAD_BYTES,
            "payload is {} bytes",
            payload.len()
        );
        let value: serde_json::Value = serde_json::from_str(&payload).expect("valid json");
        assert_eq!(value["id"], 7);
        // A normal prompt travels untruncated.
        let plain = request_payload(1, "Confirm git commit: git commit -m x");
        assert!(plain.contains("Confirm git commit"));
        assert!(!plain.contains("truncated"));
    }
}
