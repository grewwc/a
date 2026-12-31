use std::{
    ffi::OsString,
    fs,
    os::unix::fs::PermissionsExt,
    time::{Duration, Instant},
};

use aios_kernel::primitives::LlmUsageReceipt;
use serde_json::{Value, json};

use crate::ai::{
    background::{
        capture_serve_frames, has_captured_serve_frame, with_serve_live_streaming_for_test,
    },
    history::{
        ProxyDeliveryAttempt, ProxySideNoteResolution, StoredMessage, begin_proxy_delivery_attempt,
        proxy_input_images, proxy_side_note_author, read_proxy_delivery_attempt,
        read_proxy_delivery_reply, save_proxy_delivery_reply, truncate_history_messages,
    },
    provider::ReasoningEffort,
    serve_confirm::{TestConfirmationChannel, with_test_confirmation_channel},
    tools::storage::token_usage_store,
    tools::task_tools::flush_pending_usage_settlements,
};

use super::{super::side_note::*, *};

const BACKENDS: [BackendId; 2] = [BackendId::CODEX, BackendId::TRAECLI];
const INITIAL: &str = "  Initial @skills:literal\n🌱 ";
const NOTE: &str = "Identical side note";
const TEST_DEADLINE: Duration = Duration::from_secs(12);

struct Fixture {
    root: PathBuf,
    backend: BackendId,
    binary_env: &'static str,
    previous: Option<OsString>,
    _env: std::sync::MutexGuard<'static, ()>,
}

impl Fixture {
    fn new(backend: BackendId, scenario: &str) -> Self {
        let env = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("proxy-app-server-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        fs::write(
            root.join("fake_server.py"),
            include_str!("../../tools/task_tools/app_server/fake_server.py"),
        )
        .unwrap();
        fs::write(root.join("thread-id"), uuid::Uuid::new_v4().to_string()).unwrap();
        let binary = root.join(backend.as_str());
        fs::write(&binary, format!(
            "#!/bin/sh\nfixture_dir=$(dirname \"$0\")\nAPP_SERVER_FIXTURE_ENV=inherited exec python3 \"$fixture_dir/fake_server.py\" {} {scenario} \"$fixture_dir\" \"$@\"\n",
            backend.as_str(),
        )).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        let binary_env = backend
            .resolve()
            .descriptor()
            .model_discovery
            .unwrap()
            .binary_env;
        let previous = std::env::var_os(binary_env);
        // Model other CLI configuration with the production binary override.
        unsafe { std::env::set_var(binary_env, binary) };
        Self {
            root,
            backend,
            binary_env,
            previous,
            _env: env,
        }
    }

    fn app(&self) -> App {
        fixture_app(&self.root, self.backend, true)
    }

    async fn wait_for(&self, marker: &str) {
        while !self.root.join(marker).exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn rows(&self, app: &App) -> Vec<StoredMessage> {
        SessionStore::new(&app.config.history_file)
            .read_stored_messages(&app.session_id, 0)
            .unwrap()
    }

    fn wire_messages(&self) -> impl Iterator<Item = Value> {
        fs::read_to_string(self.root.join("wire.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>()
            .into_iter()
    }

    fn wire(&self, method: &str) -> Vec<Value> {
        self.wire_messages()
            .filter(|message| message["method"] == method)
            .collect()
    }

    fn approval_responses(&self) -> Vec<Value> {
        self.wire_messages()
            .filter(|message| message.get("method").is_none())
            .collect()
    }
}

fn fixture_app(root: &Path, backend: BackendId, serve_child: bool) -> App {
    let mut app = super::super::tests::test_app("build");
    app.config.history_file = root.join("history.sqlite");
    app.session_id = "serve-proxy-app-server".to_owned();
    app.session_history_file =
        SessionStore::new(&app.config.history_file).session_history_file(&app.session_id);
    app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
    if serve_child {
        restore_serve_mode(&mut app).unwrap();
    }
    if app.proxy_mode.is_none() {
        enter_mode(&mut app, Some(backend), Some("fixture-model")).unwrap();
    }
    app
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe {
            if let Some(binary) = &self.previous {
                std::env::set_var(self.binary_env, binary);
            } else {
                std::env::remove_var(self.binary_env);
            }
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn run<T>(future: impl Future<Output = T>) -> (T, Vec<(ServeLiveKind, String)>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (result, frames) = capture_serve_frames(|| {
        with_serve_live_streaming_for_test(true, || {
            runtime.block_on(async { tokio::time::timeout(TEST_DEADLINE, future).await })
        })
    });
    (
        result.unwrap_or_else(|error| panic!("{error}: {frames:?}")),
        frames,
    )
}

fn queue(history: &Path, note: &str) -> String {
    push_web_side_note(history, note).unwrap();
    list_pending_web_side_notes(history)
        .unwrap()
        .pop()
        .unwrap()
        .delivery_id
        .unwrap()
}

async fn wait_for_preview_activity() {
    while !has_captured_serve_frame(ServeLiveKind::ProxyActivity) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn submit_with_note_after_preview(app: &mut App) -> (String, Vec<(ServeLiveKind, String)>) {
    let history = app.session_history_file.clone();
    run(async {
        let enqueue = async {
            wait_for_preview_activity().await;
            queue(&history, NOTE)
        };
        let (result, delivery) = tokio::join!(submit_in_mode(app, INITIAL, true, &[]), enqueue);
        result.unwrap();
        delivery
    })
}

async fn approval_frame(channel: &mut TestConfirmationChannel, expected: ServeLiveKind) -> Value {
    let (kind, payload) = channel.frames.recv().await.unwrap();
    assert_eq!(kind, expected, "{payload}");
    serde_json::from_str(&payload).unwrap()
}

#[test]
fn proxy_approval_serve_forwards_before_turn_start_ack() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-confirm");
        let mut app = fixture.app();
        let (result, frames) = with_test_confirmation_channel(|mut channel| {
            run(async {
                let answer = async {
                    let mut previous = None;
                    for (details, answer) in [
                        (
                            &[
                                "printf fixture",
                                "Working directory",
                                "exercise CLI approval",
                            ][..],
                            Some("yes"),
                        ),
                        (&["file changes", "fixture.txt", "Grant root"], Some("no")),
                        (&["printf denied"], Some("no")),
                        (&["command execution", r#"["printf","legacy"]"#], None),
                        (&["file changes", "old.txt", "delete"], Some("yes")),
                        (
                            &["additional permissions", r#""network":{"enabled":true}"#],
                            Some("yes"),
                        ),
                    ] {
                        let request =
                            approval_frame(&mut channel, ServeLiveKind::ConfirmRequest).await;
                        let id = request["id"].as_u64().unwrap();
                        let prompt = request["prompt"].as_str().unwrap();
                        assert!(prompt.contains(backend.resolve().descriptor().text.display_name));
                        assert!(
                            details.iter().all(|detail| prompt.contains(detail)),
                            "{prompt}"
                        );
                        if let Some(old) = previous {
                            channel.reply(old, Some("yes"));
                        } else {
                            // The backend is blocked before acknowledging turn/start.
                            wait_for_preview_activity().await;
                        }
                        channel.reply(id, answer);
                        let done = approval_frame(&mut channel, ServeLiveKind::ConfirmDone).await;
                        assert_eq!(done["id"], id);
                        previous = Some(id);
                    }
                };
                tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), answer).0
            })
        });
        result.unwrap();
        assert!(
            !frames
                .iter()
                .any(|(kind, _)| *kind == ServeLiveKind::RequestError),
            "{frames:?}"
        );
        let start_id = fixture.wire("turn/start")[0]["id"].as_u64().unwrap();
        let responses = fixture.approval_responses();
        assert_eq!(
            &responses[..9],
            &[
                json!({"id": start_id, "result": {"decision": "accept"}}),
                json!({"id": start_id.to_string(), "result": {"decision": "decline"}}),
                json!({"id": "command-denied", "result": {"decision": "decline"}}),
                json!({"id": "legacy-command", "result": {"decision": "abort"}}),
                json!({"id": "legacy-patch", "result": {"decision": "approved"}}),
                json!({"id": "permissions", "result": {"permissions": {"network": {"enabled": true}}, "scope": "turn"}}),
                json!({"id": "wrong-turn", "result": {"decision": "decline"}}),
                json!({"id": "input", "result": {"answers": {}}}),
                json!({"id": "elicitation", "result": {"action": "decline"}}),
            ]
        );
        assert_eq!(responses.len(), 10);
        assert_eq!(responses[9]["id"], "unknown");
        assert_eq!(responses[9]["error"]["code"], -32601);
        assert_eq!(fixture.rows(&app)[1].message.content, "Approval reply");
    }
}

#[test]
fn proxy_approval_fails_closed_without_an_answer_channel() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-confirm-unavailable");
    let mut app = fixture.app();
    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
    result.unwrap();
    let responses = fixture.approval_responses();
    assert_eq!(responses.len(), 10);
    for response in &responses[..3] {
        assert_eq!(response["result"], json!({"decision": "decline"}));
    }
    for response in &responses[3..5] {
        assert_eq!(
            response["result"]["decision"]["denied"]["rejection"],
            "No approval was granted"
        );
    }
    assert_eq!(
        responses[5]["result"],
        json!({"permissions": {}, "scope": "turn"})
    );
    assert!(
        !frames.iter().any(|(kind, _)| matches!(
            kind,
            ServeLiveKind::ConfirmRequest | ServeLiveKind::RequestError
        )),
        "{frames:?}"
    );
    assert_eq!(fixture.rows(&app)[1].message.content, "Approval reply");
}

#[test]
fn proxy_local_app_server_requires_reply_or_tool_activity() {
    for (scenario, succeeds) in [
        ("serve-local-compaction-only", false),
        ("serve-local-command-only", true),
    ] {
        let fixture = Fixture::new(BackendId::TRAECLI, scenario);
        let mut app = fixture_app(&fixture.root, fixture.backend, false);
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, false, &[]));
        result.unwrap();
        let error = frames.iter().find_map(|(kind, text)| {
            (*kind == ServeLiveKind::RequestError).then_some(text.as_str())
        });
        assert_eq!(
            error,
            (!succeeds)
                .then_some("[proxy] traecli: The backend turn ended without an assistant reply."),
        );
    }
}

#[test]
fn proxy_approval_stop_shutdown_and_eof_cancel_before_start_ack() {
    for scenario in [
        "serve-confirm-stop",
        "serve-confirm-shutdown",
        "serve-confirm-eof",
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let cancel = app.cancel_stream.clone();
        let shutdown = app.shutdown.clone();
        with_test_confirmation_channel(|mut channel| {
            run(async {
                let stop = async {
                    let request = approval_frame(&mut channel, ServeLiveKind::ConfirmRequest).await;
                    match scenario {
                        "serve-confirm-stop" => cancel.store(true, Ordering::Release),
                        "serve-confirm-shutdown" => shutdown.store(true, Ordering::Release),
                        _ => channel.close(),
                    }
                    let done = approval_frame(&mut channel, ServeLiveKind::ConfirmDone).await;
                    assert_eq!(done["id"], request["id"]);
                    channel.reply(request["id"].as_u64().unwrap(), Some("yes"));
                };
                tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), stop)
                    .0
                    .unwrap();
            });
        });
        let id = &fixture.wire("turn/start")[0]["id"];
        assert_eq!(
            fixture.approval_responses(),
            [json!({"id": id, "result": {"decision": "cancel"}})]
        );
        assert_eq!(
            fixture.wire("turn/interrupt").len(),
            usize::from(scenario != "serve-confirm-eof")
        );
    }
}

#[test]
fn proxy_approval_disconnect_and_turn_end_close_pending_questions() {
    for scenario in ["serve-confirm-disconnect", "serve-confirm-completed"] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let (result, frames) = with_test_confirmation_channel(|mut channel| {
            run(async {
                let release = async {
                    let request = approval_frame(&mut channel, ServeLiveKind::ConfirmRequest).await;
                    fs::write(fixture.root.join("release-approval"), b"").unwrap();
                    let done = approval_frame(&mut channel, ServeLiveKind::ConfirmDone).await;
                    assert_eq!(done["id"], request["id"]);
                    channel.reply(request["id"].as_u64().unwrap(), Some("yes"));
                };
                tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), release).0
            })
        });
        result.unwrap();
        assert!(fixture.approval_responses().is_empty());
        assert_eq!(
            frames
                .iter()
                .any(|(kind, payload)| *kind == ServeLiveKind::RequestError
                    && payload.contains("stdout closed")),
            scenario == "serve-confirm-disconnect",
            "{scenario}: {frames:?}"
        );
    }
}

#[test]
fn proxy_approval_backend_resolution_ignores_late_answer() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-confirm-resolved");
    let mut app = fixture.app();
    with_test_confirmation_channel(|mut channel| {
        run(async {
            let answer = async {
                let request = approval_frame(&mut channel, ServeLiveKind::ConfirmRequest).await;
                let expired = request["id"].as_u64().unwrap();
                fs::write(fixture.root.join("release-approval"), b"").unwrap();
                let done = approval_frame(&mut channel, ServeLiveKind::ConfirmDone).await;
                assert_eq!(done["id"], expired);
                let next = approval_frame(&mut channel, ServeLiveKind::ConfirmRequest).await;
                let next_id = next["id"].as_u64().unwrap();
                assert_ne!(expired, next_id);
                channel.reply(expired, Some("yes"));
                channel.reply(next_id, Some("no"));
                let done = approval_frame(&mut channel, ServeLiveKind::ConfirmDone).await;
                assert_eq!(done["id"], next_id);
            };
            tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), answer)
                .0
                .unwrap();
        });
    });
    let id = fixture.wire("turn/start")[0]["id"]
        .as_u64()
        .unwrap()
        .to_string();
    assert_eq!(
        fixture.approval_responses(),
        [json!({"id": id, "result": {"decision": "decline"}})]
    );
    assert_eq!(fixture.rows(&app)[1].message.content, "Approval reply");
}

#[test]
fn proxy_approval_requires_app_server_in_interactive_modes() {
    for serve_child in [false, true] {
        let fixture = Fixture::new(BackendId::TRAECLI, "serve-legacy");
        let mut app = fixture_app(&fixture.root, fixture.backend, serve_child);
        let (result, frames) = with_test_confirmation_channel(|_| {
            run(submit_in_mode(&mut app, INITIAL, serve_child, &[]))
        });
        result.unwrap();
        assert_app_server_compatibility_error(&frames);
        assert!(!fixture.root.join("wire.jsonl").exists());
    }
}

fn assert_app_server_compatibility_error(frames: &[(ServeLiveKind, String)]) {
    assert!(
        frames.iter().any(|(kind, payload)| {
            *kind == ServeLiveKind::RequestError
                && payload.contains("require a CLI version with app-server support")
        }),
        "{frames:?}"
    );
}

#[test]
fn proxy_approval_local_terminal_forwards_and_resumes() {
    const FIXTURE_ENV: &str = "RUST_TOOLS_TEST_PROXY_APPROVAL_PTY";
    if let Some(root) = std::env::var_os(FIXTURE_ENV).map(PathBuf::from) {
        assert!(has_local_terminal());
        let mut app = fixture_app(&root, BackendId::CODEX, false);
        let assets =
            SessionStore::new(&app.config.history_file).session_assets_dir(&app.session_id);
        fs::create_dir_all(&assets).unwrap();
        for path in [
            root.join("relative.png"),
            root.join("absolute.png"),
            assets.join("paste.png"),
        ] {
            fs::write(path, b"fixture image").unwrap();
        }
        let raw = format!(
            "Look [[image:./relative.png]]at [[image:{}]]these[[image:paste.png]]",
            root.join("absolute.png").display(),
        );
        let input::Submission::Proxy(prompt) =
            input::prepare_submission(&mut app, raw.clone(), true).unwrap()
        else {
            panic!("expected a terminal proxy submission");
        };
        assert_eq!(prompt, raw);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(runtime_ctx::SUBAGENT_CWD.scope(root.clone(), async {
            submit_in_mode(&mut app, &prompt, false, &[]).await.unwrap();
            assert!(app.proxy_mode.as_ref().unwrap().thread.is_some());
            submit_in_mode(&mut app, "Continue locally", false, &[])
                .await
                .unwrap();
        }));
        let stored = SessionStore::new(&app.config.history_file)
            .read_stored_messages(&app.session_id, 0)
            .unwrap();
        assert!(
            stored.is_empty(),
            "local proxy leaves its transcript with the CLI"
        );
        return;
    }

    let fixture = Fixture::new(BackendId::CODEX, "serve-confirm-local");
    let output = std::process::Command::new("python3")
        .args([
            "-I",
            "-c",
            r#"
import errno
import os
import pty
import select
import subprocess
import sys
import time

master, slave = pty.openpty()
child = subprocess.Popen(
    [sys.argv[1], "--exact", sys.argv[2], "--nocapture"],
    stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
)
os.close(slave)
output = bytearray()
answered = 0
try:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master], [], [], 0.1)
        if ready:
            try:
                output.extend(os.read(master, 4096))
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                break
        prompts = output.count(b"Allow? (y/n, Esc to cancel)")
        if answered == 0 and prompts == 1:
            os.write(master, b"\x1b[")
            time.sleep(0.075)
            os.write(master, b"A\x1bOB\x1b[5n" + "猫".encode() + b"\x7fyy")
            answered = 1
        elif answered == 1 and prompts == 2:
            os.write(master, b"\x04")
            answered = 2
    assert child.wait(timeout=1) == 0
    assert answered == 2
    for text in (b"printf fixture", b"fixture.txt", b"Approval reply", b"Resumed reply"):
        assert text in output, text
except BaseException:
    sys.stderr.buffer.write(output)
    raise
finally:
    if child.poll() is None:
        child.kill()
        child.wait()
    os.close(master)
"#,
        ])
        .arg(std::env::current_exe().unwrap())
        .arg(format!(
            "{}::proxy_approval_local_terminal_forwards_and_resumes",
            module_path!().split_once("::").unwrap().1,
        ))
        .env(FIXTURE_ENV, &fixture.root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let starts = fixture.wire("turn/start");
    let first = starts[0]["params"]["input"].as_array().unwrap();
    assert_eq!(first[0]["text"], "Look at these");
    assert_eq!(first.len(), 4);
    for (image, name) in first[1..]
        .iter()
        .zip(["relative.png", "absolute.png", "paste.png"])
    {
        assert_eq!(image["type"], "localImage");
        assert!(Path::new(image["path"].as_str().unwrap()).ends_with(name));
    }
    let thread = fs::read_to_string(fixture.root.join("thread-id")).unwrap();
    assert_eq!(
        fixture.wire("thread/resume")[0]["params"]["threadId"],
        thread
    );
    assert_eq!(starts[1]["params"]["input"][0]["text"], "Continue locally");
    assert_eq!(
        fixture.approval_responses(),
        [
            json!({"id": starts[0]["id"], "result": {"decision": "accept"}}),
            json!({"id": starts[0]["id"].as_u64().unwrap().to_string(), "result": {"decision": "cancel"}}),
        ]
    );
}

fn continuation_fixture(backend: BackendId, turns: Value) -> Fixture {
    let fixture = Fixture::new(backend, "serve-continuation");
    fs::write(fixture.root.join("turns.json"), turns.to_string()).unwrap();
    fixture
}

fn message_event(text: &str, phase: Option<&str>) -> Value {
    let mut item = json!({"type": "agentMessage", "id": "message", "text": text});
    if let Some(phase) = phase {
        item["phase"] = json!(phase);
    }
    json!(["item/completed", {"item": item}])
}

fn assert_proxy_transcript(fixture: &Fixture, app: &App, expected: &[&str]) {
    let rows = fixture.rows(app);
    assert_eq!(
        rows.iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect::<Vec<_>>(),
        expected
    );
    for pair in rows.chunks_exact(2) {
        assert_eq!(pair[0].message.role, "user");
        assert_eq!(pair[1].message.role, "assistant");
        assert_eq!(pair[1].proxy_input_message_id, Some(pair[0].message_id));
    }
}

#[test]
fn proxy_app_server_continuation_combines_failed_progress_and_same_thread_reply() {
    for backend in BACKENDS {
        let fixture = continuation_fixture(
            backend,
            json!([
                {"status": "failed", "events": [
                    ["item/agentMessage/delta", {"itemId": "message", "delta": "Draft 🧭"}]
                ]},
                {"status": "completed", "events": [message_event("Done", Some("final_answer"))]}
            ]),
        );
        let mut app = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        let starts = fixture.wire("turn/start");
        assert_eq!(starts.len(), 2);
        assert_eq!(
            starts[1]["params"]["threadId"],
            starts[0]["params"]["threadId"]
        );
        assert_eq!(starts[1]["params"]["effort"], "high");
        assert_eq!(starts[1]["params"]["input"].as_array().unwrap().len(), 1);
        assert_ne!(starts[1]["params"]["input"][0]["text"], INITIAL);
        assert!(
            !frames
                .iter()
                .any(|(kind, _)| *kind == ServeLiveKind::RequestError)
        );
        assert_proxy_transcript(&fixture, &app, &[INITIAL, "Draft 🧭\n\nDone"]);
    }
}

#[test]
fn proxy_app_server_continuation_replay_empty_item_keeps_failed_draft() {
    for with_command in [false, true] {
        let mut events = vec![
            json!(["item/agentMessage/delta", {"itemId": "message", "delta": "Draft 🧭"}]),
            message_event("", None),
        ];
        if with_command {
            events.push(json!(["item/completed", {"item": {"id":"cmd", "type":"commandExecution", "command":"pwd", "exitCode":0}}]));
        }
        let fixture = continuation_fixture(
            BackendId::CODEX,
            json!([
                {"status":"failed", "events":events},
                {"status":"completed", "events":[message_event("Done", None)]}
            ]),
        );
        let mut app = fixture.app();
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_proxy_transcript(&fixture, &app, &[INITIAL, "Draft 🧭\n\nDone"]);
        if with_command {
            assert_eq!(fixture.rows(&app)[1].proxy_activity_offsets, Some(vec![8]));
        }
    }
}

#[test]
fn proxy_app_server_continuation_replay_persists_the_successful_items_body() {
    for (completion, with_command, expected, succeeds) in [
        (Some(""), false, "Draft 🧭\n\nDone", true),
        (Some("Corrected"), false, "Draft 🧭\n\nCorrected", true),
        (None, false, "Draft 🧭\n\nDone", false),
        (None, true, "Draft 🧭\n\nDone", true),
    ] {
        let mut events = Vec::new();
        if with_command {
            events.push(json!(["item/completed", {"item":{
                "type":"commandExecution", "id":"pwd", "command":"pwd", "status":"completed", "exitCode":0
            }}]));
        }
        events.push(json!(["item/agentMessage/delta", {"itemId":"message", "delta":"Done"}]));
        if let Some(body) = completion {
            events.push(message_event(body, None));
        }
        let fixture = continuation_fixture(
            BackendId::CODEX,
            json!([
                {"status":"failed", "events":[["item/agentMessage/delta", {"itemId":"message", "delta":"Draft 🧭"}]]},
                {"status":"completed", "events":events}
            ]),
        );
        let mut app = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_proxy_transcript(&fixture, &app, &[INITIAL, expected]);
        if with_command {
            let reply = &fixture.rows(&app)[1];
            assert_eq!(reply.proxy_activity, ["[codex] command: pwd"]);
            assert_eq!(reply.proxy_activity_offsets, Some(vec![8]));
        }
        let errors: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::RequestError)
            .map(|(_, text)| text.as_str())
            .collect();
        if succeeds {
            assert!(errors.is_empty(), "{errors:?}");
        } else {
            assert_eq!(errors, ["[proxy] codex: Fixture failure 0"]);
        }
    }
}

#[test]
fn proxy_app_server_continuation_replay_terminal_start_ack_owns_the_outcome() {
    for (ack, status, events, continues) in [
        (
            "beforeItems",
            "failed",
            vec![message_event("Part", None)],
            true,
        ),
        (
            "afterItems",
            "failed",
            vec![message_event("Part", None)],
            true,
        ),
        ("afterItems", "failed", vec![], false),
        (
            "afterItems",
            "completed",
            vec![message_event("Part", Some("commentary"))],
            true,
        ),
        (
            "beforeItems",
            "completed",
            vec![message_event("Part", None)],
            false,
        ),
        (
            "beforeItems",
            "interrupted",
            vec![message_event("Part", Some("commentary"))],
            false,
        ),
    ] {
        let mut turns = vec![json!({"terminalAck":ack, "status":status, "events":events})];
        let mut expected = vec![INITIAL];
        if continues {
            turns.push(json!({"status":"completed", "events":[message_event("Done", None)]}));
            expected.push("Part\n\nDone");
        } else if !events.is_empty() {
            expected.push("Part");
        }
        let fixture = continuation_fixture(BackendId::CODEX, json!(turns));
        let mut app = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert_eq!(
            fixture.wire("turn/start").len(),
            turns.len(),
            "{ack} {status}"
        );
        assert_proxy_transcript(&fixture, &app, &expected);
        let errors: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::RequestError)
            .map(|(_, text)| text.as_str())
            .collect();
        if status == "failed" && !continues {
            assert_eq!(errors, ["[proxy] codex: Fixture failure 0"]);
        } else {
            assert!(errors.is_empty(), "{errors:?}");
        }
    }
}

#[test]
fn proxy_app_server_continuation_replay_empty_success_reports_original_failure() {
    for serve_child in [true, false] {
        let fixture = continuation_fixture(
            BackendId::CODEX,
            json!([
                {"status":"failed", "events":[message_event("Draft", None)]},
                {"status":"completed", "events":[]}
            ]),
        );
        let mut app = fixture_app(&fixture.root, fixture.backend, serve_child);
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, serve_child, &[]));
        result.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), 2);
        let errors: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::RequestError)
            .map(|(_, text)| text.as_str())
            .collect();
        assert_eq!(errors, ["[proxy] codex: Fixture failure 0"]);
        if serve_child {
            assert_proxy_transcript(&fixture, &app, &[INITIAL, "Draft"]);
        }
    }
}

#[test]
fn proxy_app_server_continuation_replay_terminal_retries_delta_only_progress() {
    let fixture = continuation_fixture(
        BackendId::CODEX,
        json!([
            {"status":"failed", "events":[
                ["item/agentMessage/delta", {"itemId":"message", "delta":"Draft "}],
                ["item/agentMessage/delta", {"itemId":"message", "delta":"🧭"}]
            ]},
            {"status":"completed", "events":[message_event("Done", None)]}
        ]),
    );
    let mut app = fixture_app(&fixture.root, fixture.backend, false);
    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, false, &[]));
    result.unwrap();
    assert_eq!(fixture.wire("turn/start").len(), 2);
    let text: Vec<_> = frames
        .iter()
        .filter(|(kind, _)| *kind == ServeLiveKind::Delta)
        .map(|(_, text)| text.as_str())
        .collect();
    assert_eq!(text, ["Draft 🧭", "\n\n", "Done"]);
}

#[test]
fn proxy_app_server_continuation_replay_steer_uses_only_the_notes_own_output() {
    for receipt in ["history", "live"] {
        for (status, after_phase, continues) in [
            ("failed", None, false),
            ("completed", None, false),
            ("failed", Some("final_answer"), true),
            ("completed", Some("commentary"), true),
            ("completed", Some("final_answer"), false),
        ] {
            let after: Vec<_> = after_phase
                .into_iter()
                .map(|phase| {
                    json!(["item/completed", {"item": {
                        "type":"agentMessage", "id":"after-note", "text":"After", "phase":phase
                    }}])
                })
                .collect();
            let mut turns = vec![json!({"status":status, "steer":receipt,
                "events":[message_event("Before", Some("commentary"))], "afterSteer":after})];
            if continues {
                turns.push(json!({"status":"completed", "events":[message_event("Done", None)]}));
            }
            let fixture = continuation_fixture(BackendId::CODEX, json!(turns));
            let mut app = fixture.app();
            queue(&app.session_history_file, NOTE);
            let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
            result.unwrap();
            assert_eq!(
                fixture.wire("thread/read").len(),
                usize::from(receipt == "history")
            );
            assert_eq!(
                fixture.wire("turn/start").len(),
                turns.len(),
                "{receipt} {status} {after_phase:?}"
            );
            let mut expected = vec![INITIAL, "Before", NOTE];
            if after_phase.is_some() {
                expected.push(if continues { "After\n\nDone" } else { "After" });
            }
            assert_proxy_transcript(&fixture, &app, &expected);
            let errors: Vec<_> = frames
                .iter()
                .filter(|(kind, _)| *kind == ServeLiveKind::RequestError)
                .map(|(_, text)| text.as_str())
                .collect();
            if status == "failed" && !continues {
                assert_eq!(errors, ["[proxy] codex: Fixture failure 0"]);
            } else {
                assert!(errors.is_empty(), "{errors:?}");
            }
        }
    }
}

#[test]
fn proxy_app_server_continuation_replay_recovers_the_notes_own_draft_policy() {
    for continued in [false, true] {
        let mut turns = Vec::new();
        if continued {
            turns.push(json!({"status":"failed", "events":[
                ["item/agentMessage/delta", {"itemId":"message", "delta":"Draft 🧭"}]
            ]}));
        }
        turns.push(json!({"status":"completed", "steer":"summary", "events":[
            ["item/completed", {"item":{
                "type":"commandExecution", "id":"pwd", "command":"pwd", "status":"completed", "exitCode":0
            }}],
            ["item/started", {"item":{"type":"agentMessage", "id":"message", "text":""}}],
            ["item/agentMessage/delta", {"itemId":"message", "delta":"Done"}]
        ], "afterSteer":[
            ["item/started", {"item":{"type":"agentMessage", "id":"after-note", "text":""}}],
            ["item/agentMessage/delta", {"itemId":"after-note", "delta":"Unconfirmed note preview"}],
            ["item/completed", {"item":{
                "type":"commandExecution", "id":"note-tool", "command":"printf note", "status":"completed", "exitCode":0
            }}]
        ]}));
        let fixture = continuation_fixture(BackendId::CODEX, json!(turns));
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let (delivery, _) = submit_with_note_after_preview(&mut app);
        assert_eq!(fixture.wire("turn/start").len(), turns.len());
        assert_eq!(fixture.wire("thread/read").len(), 1);
        assert!(read_proxy_delivery_reply(&history).unwrap().is_some());
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            None
        );
        assert_proxy_transcript(
            &fixture,
            &app,
            &[INITIAL, if continued { "Draft 🧭" } else { "" }],
        );
        drop(app);

        let mut reopened = fixture.app();
        run(submit_in_mode(&mut reopened, "Continue", true, &[]))
            .0
            .unwrap();
        let preceding = if continued {
            "Draft 🧭\n\nDone"
        } else {
            "Done"
        };
        assert_proxy_transcript(
            &fixture,
            &reopened,
            &[INITIAL, preceding, NOTE, "", "Continue", "Resumed reply"],
        );
        let rows = fixture.rows(&reopened);
        assert_eq!(rows[1].proxy_activity, ["[codex] command: pwd"]);
        assert_eq!(rows[3].proxy_activity, ["[codex] command: printf note"]);
        assert_eq!(rows[3].proxy_activity_offsets, Some(vec![0]));
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            Some(rows[2].message_id)
        );
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        assert_eq!(fixture.wire("thread/read").len(), 2);
    }
}

#[test]
fn proxy_app_server_continuation_checks_the_last_explicit_completed_phase() {
    for (phase, continues) in [
        (Some("commentary"), true),
        (Some("partial_answer"), true),
        (None, false),
        (Some("final_answer"), false),
        (Some("unknown"), false),
    ] {
        let first = json!({"type": "agentMessage", "id": "earlier", "phase": "commentary", "text": "Earlier"});
        let mut turns = vec![json!({"status": "completed", "events": [
            ["item/completed", {"item": first}], message_event("Same words", phase)
        ]})];
        let expected = if continues {
            turns.push(json!({"status":"completed", "events":[message_event("Done", None)]}));
            "Earlier\n\nSame words\n\nDone"
        } else {
            "Earlier\n\nSame words"
        };
        let fixture = continuation_fixture(BackendId::CODEX, json!(turns));
        let mut app = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), turns.len(), "{phase:?}");
        assert!(
            !frames
                .iter()
                .any(|(kind, _)| *kind == ServeLiveKind::RequestError)
        );
        assert_proxy_transcript(&fixture, &app, &[INITIAL, expected]);
    }
}

#[test]
fn proxy_app_server_continuation_stops_on_an_empty_or_failed_retry_and_at_the_limit() {
    let phase = Some("partial_answer");
    let partial = json!({"status":"completed", "events":[message_event("Part", phase)]});
    let failed = json!({"status":"failed", "events":[message_event("Draft", None)]});
    let empty = json!({"status":"failed", "events":[]});
    for (turns, expected, error) in [
        (vec![empty.clone()], None, "Fixture failure 0"),
        (
            vec![failed.clone(), empty],
            Some("Draft"),
            "Fixture failure 1",
        ),
        (
            vec![failed.clone(), failed],
            Some("Draft\n\nDraft"),
            "Fixture failure 1",
        ),
        (
            vec![partial.clone(), partial.clone(), partial],
            Some("Part\n\nPart\n\nPart"),
            "The backend turn ended with a nonfinal assistant message.",
        ),
    ] {
        let fixture = continuation_fixture(BackendId::CODEX, json!(turns));
        let mut app = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), turns.len());
        assert!(
            frames
                .iter()
                .any(|(kind, text)| *kind == ServeLiveKind::RequestError
                    && text == &format!("[proxy] codex: {error}")),
            "{frames:?}"
        );
        let expected: Vec<_> = std::iter::once(INITIAL).chain(expected).collect();
        assert_proxy_transcript(&fixture, &app, &expected);
    }
}

#[test]
fn proxy_app_server_continuation_yields_to_a_queued_note_or_stop() {
    for action in ["side note", "cancel", "shutdown"] {
        let side_note = action == "side note";
        let mut turns = vec![json!({
            "status":"failed", "events":[message_event("Part", None)],
            "terminalAck": side_note.then_some("beforeItems"), "waitForInterrupt": !side_note
        })];
        if side_note {
            turns.push(json!({"status":"completed", "events":[message_event("Note reply", None)]}));
        }
        let fixture = continuation_fixture(BackendId::CODEX, json!(turns));
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let stop = match action {
            "cancel" => Some(app.cancel_stream.clone()),
            "shutdown" => Some(app.shutdown.clone()),
            _ => {
                // The note is already pending when the terminal acknowledgement arrives.
                queue(&history, NOTE);
                None
            }
        };
        let (result, frames) = run(async {
            let control = async {
                if let Some(stop) = stop {
                    fixture.wait_for("interruptible-0").await;
                    stop.store(true, Ordering::Release);
                }
            };
            tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), control).0
        });
        result.unwrap();
        let starts = fixture.wire("turn/start");
        assert_eq!(starts.len(), turns.len(), "{action}: {frames:?}");
        if side_note {
            assert_eq!(starts[1]["params"]["input"][0]["text"], NOTE);
            assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
            assert_proxy_transcript(&fixture, &app, &[INITIAL, "Part", NOTE, "Note reply"]);
        } else {
            assert_proxy_transcript(&fixture, &app, &[INITIAL, "Part"]);
        }
    }
}

#[test]
fn proxy_app_server_continuation_interrupts_an_active_follow_up() {
    let fixture = continuation_fixture(
        BackendId::CODEX,
        json!([
            {"status": "failed", "events": [message_event("First", None)]},
            {"status": "interrupted", "waitForInterrupt": true, "events": [
                ["item/agentMessage/delta", {"itemId": "message", "delta": "Next draft"}]
            ]}
        ]),
    );
    let mut app = fixture.app();
    let cancel = app.cancel_stream.clone();
    run(async {
        let stop = async {
            fixture.wait_for("interruptible-1").await;
            cancel.store(true, Ordering::Release);
        };
        tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), stop)
            .0
            .unwrap();
    });
    assert_eq!(fixture.wire("turn/start").len(), 2);
    assert_eq!(fixture.wire("turn/interrupt").len(), 1);
    assert_proxy_transcript(&fixture, &app, &[INITIAL, "First\n\nNext draft"]);
}

#[test]
fn proxy_app_server_continuation_also_runs_in_the_local_terminal() {
    let fixture = continuation_fixture(
        BackendId::CODEX,
        json!([
            {"status": "failed", "events": [message_event("First", None)]},
            {"status": "completed", "events": [message_event("Done", None)]}
        ]),
    );
    let mut app = fixture_app(&fixture.root, fixture.backend, false);
    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, false, &[]));
    result.unwrap();
    assert_eq!(fixture.wire("turn/start").len(), 2);
    assert!(
        !frames
            .iter()
            .any(|(kind, _)| *kind == ServeLiveKind::RequestError)
    );
}

#[test]
fn proxy_app_server_continuation_records_successful_activity_with_or_without_start() {
    for started in [false, true] {
        let mut events = Vec::new();
        for item in [
            json!({"type":"commandExecution", "id":"cmd", "command":"pwd", "exitCode":0}),
            json!({"type":"fileChange", "id":"file", "changes":[{"path":"x.rs"}]}),
            json!({"type":"mcpToolCall", "id":"tool", "server":"fixture", "tool":"read"}),
        ] {
            if started {
                events.push(json!(["item/started", {"item":item}]));
            }
            events.push(json!(["item/completed", {"item":item}]));
        }
        let fixture = continuation_fixture(
            BackendId::CODEX,
            json!([
                {"status":"failed", "events":events},
                {"status":"completed", "events":[message_event("Done", None)]},
            ]),
        );
        let mut app = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_proxy_transcript(&fixture, &app, &[INITIAL, "Done"]);
        let rows = fixture.rows(&app);
        assert_eq!(
            rows[1].proxy_activity,
            [
                "[codex] command: pwd",
                "[codex] file change: x.rs",
                "[codex] tool fixture.read"
            ]
        );
        let live: Vec<Value> = proxy_activity_payloads(&frames)
            .iter()
            .map(|p| serde_json::from_str(p).unwrap())
            .collect();
        assert_eq!(live.len(), rows[1].proxy_activity.len());
        for (i, item) in live.iter().enumerate() {
            assert_eq!(item["text"], rows[1].proxy_activity[i]);
            assert_eq!(item["proxy_activity_index"], i);
            assert_eq!(item["proxy_input_message_id"], rows[0].message_id);
        }
    }
}

#[test]
fn proxy_app_server_persists_phases_and_tool_failure_at_their_offsets() {
    use crate::ai::history::{ProxyMessagePhase::*, ProxyPhaseSpan};

    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-phased-reply");
        let mut app = fixture.app();
        let (result, _) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        let rows = fixture.rows(&app);
        assert_eq!(rows.len(), 2);
        let reply = &rows[1];
        assert_eq!(reply.message.content, "Preview 🧭\n\nPartial\n\nFinal");
        assert_eq!(reply.proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(
            reply.proxy_phases,
            [
                ProxyPhaseSpan {
                    start: 0,
                    end: 10,
                    phase: Commentary
                },
                ProxyPhaseSpan {
                    start: 12,
                    end: 19,
                    phase: PartialAnswer
                },
                ProxyPhaseSpan {
                    start: 21,
                    end: 26,
                    phase: FinalAnswer
                },
            ]
        );
        let backend = backend.as_str();
        assert_eq!(
            reply.proxy_activity,
            [
                format!("[{backend}] web search: fixture query"),
                format!("[{backend}] tool lookup"),
                format!("[{backend}] Failed — tool lookup"),
            ]
        );
        assert_eq!(
            reply.proxy_activity_offsets.as_deref(),
            Some(&[10, 10, 19][..])
        );
    }
}

fn proxy_activity_payloads(frames: &[(ServeLiveKind, String)]) -> Vec<String> {
    let mut out = Vec::new();
    let mut pending: Option<(usize, String)> = None;
    for (kind, payload) in frames {
        match kind {
            ServeLiveKind::ProxyActivity => out.push(payload.clone()),
            ServeLiveKind::JsonStart => {
                let (header, text) = payload.split_once('\n').expect("json start header");
                let (name, bytes) = header.split_once(' ').expect("json start kind");
                if name == "proxy_activity" {
                    pending = Some((bytes.parse().expect("json byte length"), text.to_owned()));
                }
            }
            ServeLiveKind::JsonChunk => {
                if let Some((_, text)) = pending.as_mut() {
                    text.push_str(payload);
                }
            }
            ServeLiveKind::JsonEnd => {
                if let Some((expected, mut text)) = pending.take() {
                    text.push_str(payload);
                    assert_eq!(text.len(), expected);
                    out.push(text);
                }
            }
            _ => {}
        }
    }
    out
}

#[test]
fn proxy_app_server_preserves_full_long_command_in_frames_and_history() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-long-command");
        let mut app = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        let command = fs::read_to_string(fixture.root.join("long-command")).unwrap();
        assert!(
            command.len() > 4_000,
            "fixture command must exceed one atomic frame"
        );
        let tag = format!("[{}] ", backend.as_str());
        let expected = vec![
            format!("{tag}command: {command}"),
            format!("{tag}Failed — command: {command}"),
        ];
        let rows = fixture.rows(&app);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].message.content, "Done");
        assert_eq!(rows[1].proxy_activity, expected);
        assert_eq!(rows[1].proxy_activity_offsets, Some(vec![0, 0]));
        assert!(
            frames
                .iter()
                .all(|(_, payload)| payload.len() <= crate::ai::background::MAX_SERVE_FRAME_BYTES)
        );
        let payloads = proxy_activity_payloads(&frames);
        assert_eq!(payloads.len(), expected.len());
        for (index, (payload, text)) in payloads.iter().zip(&expected).enumerate() {
            let value: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(value["text"].as_str(), Some(text.as_str()));
            assert_eq!(value["proxy_input_message_id"], rows[0].message_id);
            assert_eq!(value["proxy_activity_index"], index);
        }
    }
}

#[test]
fn proxy_app_server_keeps_item_phase_across_confirmed_steer() {
    use crate::ai::history::{ProxyMessagePhase, ProxyPhaseSpan};

    for scenario in ["serve-phased-steer-repeat", "serve-phased-steer"] {
        for backend in [BackendId::TRAECLI, BackendId::CODEX] {
            let fixture = Fixture::new(backend, scenario);
            let mut app = fixture.app();
            submit_with_note_after_preview(&mut app);
            let rows = fixture.rows(&app);
            let expected = if scenario == "serve-phased-steer-repeat" {
                "Working 🧭\n\nDone"
            } else {
                "Working 🧭"
            };
            assert_eq!(
                rows.iter()
                    .map(|row| row.message.content.as_str().unwrap())
                    .collect::<Vec<_>>(),
                [INITIAL, "Preview 🧭", NOTE, expected]
            );
            assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
            assert_eq!(
                rows[3].proxy_phases,
                [ProxyPhaseSpan {
                    start: 0,
                    end: 10,
                    phase: ProxyMessagePhase::Commentary,
                }],
                "{backend:?} {scenario}"
            );
            assert_eq!(fixture.wire("turn/steer").len(), 1);
        }
    }
}

#[test]
fn same_turn_steers_follow_live_previews_preserve_order_and_settle_usage_once() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-live");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let attachment_dir = assets_dir_for_history(&history).join("attachments");
        fs::create_dir_all(&attachment_dir).unwrap();
        let image = attachment_dir.join("note 🦀.png");
        fs::write(&image, "fixture image").unwrap();
        let note_with_image = format!("Image note [[image:{}]]", image.display());
        let first_image = fixture.root.join("first image.png");
        fs::write(&first_image, "fixture image").unwrap();
        let uploads = [("first image.png".to_owned(), first_image.clone())];
        let receipt = LlmUsageReceipt {
            backend: backend.as_str(),
            thread_id: fs::read_to_string(fixture.root.join("thread-id")).unwrap(),
            turn_id: "active-turn".to_owned(),
        };
        let (ids, frames) = run(async {
            // Hold receipt persistence until the proxy has finished the turn.
            let drain_guard = token_usage_store::drain_lock();
            let enqueue = async {
                wait_for_preview_activity().await;
                [NOTE, NOTE, &note_with_image].map(|text| queue(&history, text))
            };
            let (result, ids) =
                tokio::join!(submit_in_mode(&mut app, INITIAL, true, &uploads), enqueue);
            result.unwrap();
            assert_eq!(
                token_usage_store::inflight_total_for_test(&receipt),
                Some(27)
            );
            drop(drain_guard);
            ids
        });
        flush_pending_usage_settlements(Instant::now() + Duration::from_secs(4), false).unwrap();
        assert_eq!(token_usage_store::inflight_total_for_test(&receipt), None);
        let starts = fixture.wire("turn/start");
        assert_eq!(starts.len(), 1, "{backend:?}");
        assert_eq!(starts[0]["params"]["input"][0]["text"], INITIAL);
        assert_eq!(
            starts[0]["params"]["input"][1]["path"],
            first_image.to_str().unwrap()
        );
        let steers = fixture.wire("turn/steer");
        assert_eq!(steers.len(), 3);
        for (index, (sent, text)) in steers.iter().zip([NOTE, NOTE, "Image note "]).enumerate() {
            assert_eq!(sent["params"]["expectedTurnId"], "active-turn");
            assert_eq!(sent["params"]["input"][0]["text"], text);
            if backend == BackendId::CODEX {
                assert_eq!(sent["params"]["clientUserMessageId"], ids[index]);
            }
        }
        if backend == BackendId::TRAECLI {
            let submissions: rust_tools::commonw::FastSet<_> = steers
                .iter()
                .map(|sent| sent["params"]["submissionId"].as_str().unwrap())
                .collect();
            assert_eq!(submissions.len(), 3);
        }
        assert_eq!(
            steers[2]["params"]["input"][1]["path"],
            image.to_str().unwrap()
        );

        let rows = fixture.rows(&app);
        let text: Vec<_> = rows
            .iter()
            .map(|r| r.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            text,
            [
                INITIAL,
                "Preview 🧭",
                NOTE,
                "Reply 1 🦀",
                NOTE,
                "Reply 2 🦀",
                &note_with_image,
                "Reply 3 🦀",
            ]
        );
        for (index, id) in ids.iter().enumerate() {
            let note = &rows[index * 2 + 2];
            assert_eq!(proxy_side_note_author(&note.message), Some("user"));
            assert_eq!(
                proxy_side_note_message_id(&history, id, "user").unwrap(),
                Some(note.message_id),
            );
        }
        for pair in rows.chunks_exact(2) {
            assert_eq!(pair[1].proxy_input_message_id, Some(pair[0].message_id));
            let utf16 = pair[1]
                .message
                .content
                .as_str()
                .unwrap()
                .encode_utf16()
                .count();
            assert_eq!(
                pair[1].proxy_activity_offsets.as_deref(),
                Some([utf16].as_slice())
            );
        }
        let live_notes: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .map(|(_, data)| data.parse::<i64>().unwrap())
            .collect();
        assert_eq!(
            live_notes,
            [rows[2].message_id, rows[4].message_id, rows[6].message_id]
        );
        let first_preview = frames
            .iter()
            .position(|(kind, _)| *kind == ServeLiveKind::ProxyActivity)
            .unwrap();
        let first_note = frames
            .iter()
            .position(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .unwrap();
        assert!(first_preview < first_note);
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        let usage = app.os.lock().unwrap().llm_usage_drain_since(0);
        assert_eq!(usage.len(), 1);
        assert_eq!(
            (usage[0].prompt_tokens, usage[0].completion_tokens),
            (20, 7)
        );
        assert_eq!(
            (usage[0].cached_prompt_tokens, usage[0].reasoning_tokens),
            (3, 2)
        );
        assert_eq!(usage[0].attribution.receipt.as_ref(), Some(&receipt));
    }
}

#[test]
fn proxy_steer_commit_error_still_settles_observed_usage() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-steer-commit-error");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let receipt = LlmUsageReceipt {
            backend: backend.as_str(),
            thread_id: fs::read_to_string(fixture.root.join("thread-id")).unwrap(),
            turn_id: "active-turn".to_owned(),
        };
        run(async {
            let drain_guard = token_usage_store::drain_lock();
            let enqueue = async {
                wait_for_preview_activity().await;
                let conn = rusqlite::Connection::open(&history).unwrap();
                conn.execute_batch(
                    "CREATE TRIGGER reject_steered_note BEFORE INSERT ON messages WHEN NEW.role = 'user'
                     BEGIN SELECT RAISE(ABORT, 'fixture steer commit failure'); END;",
                ).unwrap();
                queue(&history, NOTE);
            };
            let (result, ()) = tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), enqueue);
            let error = result.unwrap_err();
            assert!(
                error.to_string().contains("fixture steer commit failure"),
                "{error}"
            );
            assert_eq!(
                token_usage_store::inflight_total_for_test(&receipt),
                Some(30)
            );
            drop(drain_guard);
        });
        flush_pending_usage_settlements(Instant::now() + Duration::from_secs(4), false).unwrap();
        assert_eq!(token_usage_store::inflight_total_for_test(&receipt), None);
        let model = format!("fixture-steer-usage-{}", backend.as_str());
        let rows =
            token_usage_store::query_grouped(None, token_usage_store::UsageGroup::Model).unwrap();
        let settled = rows.iter().find(|row| row.label == model).unwrap();
        assert_eq!(
            (settled.calls, settled.input, settled.output, settled.total),
            (1, 25, 5, 30)
        );
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        assert_eq!(list_pending_web_side_notes(&history).unwrap().len(), 1);
    }
}

#[test]
fn terminal_steer_race_runs_an_unwritten_note_in_the_next_turn() {
    for (backend, scenario) in [
        (BackendId::CODEX, "serve-race"),
        (BackendId::TRAECLI, "serve-race"),
        (BackendId::CODEX, "serve-race-failed"),
        (BackendId::TRAECLI, "serve-race-failed"),
        (BackendId::CODEX, "serve-follow-up-history"),
    ] {
        let fixture = Fixture::new(backend, scenario);
        let mut app = fixture.app();
        queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        let rows = fixture.rows(&app);
        let text: Vec<_> = rows
            .iter()
            .map(|r| r.message.content.as_str().unwrap())
            .collect();
        assert_eq!(text, [INITIAL, "Preview 🧭", NOTE, "Queued reply"]);
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        if scenario == "serve-follow-up-history" {
            assert_eq!(fixture.wire("thread/read").len(), 2);
        }
        assert!(
            list_pending_web_side_notes(&app.session_history_file)
                .unwrap()
                .is_empty()
        );
        assert!(
            read_proxy_delivery_attempt(&app.session_history_file)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn proxy_accepts_steer_during_an_admitted_follow_up_turn() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-follow-up-steer");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        queue(&history, NOTE);
        let next_note = "Arrived during the follow-up";
        let (result, _) = run(async {
            let enqueue = async {
                fixture.wait_for("follow-up-preview").await;
                push_web_side_note(&history, next_note).unwrap();
            };
            let (result, ()) = tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), enqueue);
            result
        });
        result.unwrap();
        let starts = fixture.wire("turn/start");
        let steers = fixture.wire("turn/steer");
        assert_eq!(starts.len(), 2);
        assert_eq!(steers.len(), 2);
        assert_eq!(steers[1]["params"]["expectedTurnId"], "queued-turn");
        assert_eq!(steers[1]["params"]["input"][0]["text"], next_note);
        let rows = fixture.rows(&app);
        let transcript: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            transcript,
            [
                INITIAL,
                "Preview 🧭",
                NOTE,
                "Queued reply",
                next_note,
                "Steered reply",
            ]
        );
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        assert_eq!(rows[5].proxy_input_message_id, Some(rows[4].message_id));
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
    }
}

#[test]
fn proxy_codex_missing_thread_releases_pending_delivery_and_retries_on_next_submission() {
    let backend = BackendId::CODEX;
    let fixture = Fixture::new(backend, "serve-missing-thread");
    let mut app = fixture.app();
    let old_thread = uuid::Uuid::new_v4().to_string();
    let replacement = fs::read_to_string(fixture.root.join("thread-id")).unwrap();
    let cwd = runtime_ctx::effective_cwd().unwrap();
    let identity = identity(&app).unwrap();
    save_proxy_thread(&mut app, &cwd, &identity, Some(&old_thread)).unwrap();
    let history = app.session_history_file.clone();
    let previous = append_serve_input(&app, "Previous input", backend, &[]).unwrap();
    let delivery_id = queue(&history, NOTE);
    let attempt = ProxyDeliveryAttempt {
        backend: backend.as_str().to_owned(),
        thread_id: old_thread.clone(),
        turn_id: Some("previous-turn".to_owned()),
        delivery_id: delivery_id.clone(),
        submission_id: None,
    };
    begin_proxy_delivery_attempt(&history, &attempt).unwrap();
    let metadata = ProxyReplyMetadata {
        input_message_id: Some(previous),
        ..Default::default()
    };
    let prefix = "Confirmed reply prefix";
    let mut draft = reply::Reply::new(Some(previous));
    draft.complete_message("prefix".to_owned(), prefix, None);
    draft.complete_message("unconfirmed".to_owned(), "Unconfirmed old reply", None);
    save_proxy_delivery_reply(
        &history,
        &attempt,
        prefix,
        metadata,
        draft.pending_draft(Default::default()).unwrap(),
    )
    .unwrap();
    let prefix_id = fixture.rows(&app)[1].message_id;

    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
    result.unwrap();
    let rows = fixture.rows(&app);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[2].message.content, INITIAL);
    assert_eq!(rows[3].message.content, "Preview 🧭");
    assert_eq!(rows[1].message_id, prefix_id);
    assert_eq!(rows[1].message.content, prefix);
    assert_eq!(
        fixture.wire("thread/resume")[0]["params"]["threadId"],
        old_thread
    );
    assert_eq!(fixture.wire("thread/start").len(), 1);
    let starts = fixture.wire("turn/start");
    assert_eq!(starts.len(), 1);
    assert_eq!(starts[0]["params"]["threadId"], replacement);
    assert_eq!(starts[0]["params"]["input"][0]["text"], INITIAL);
    assert!(fixture.wire("turn/steer").is_empty());
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
    let notes = list_pending_web_side_notes(&history).unwrap();
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery_id.as_str()));
    assert_eq!(
        proxy_side_note_message_id(&history, &delivery_id, "user").unwrap(),
        None
    );
    assert!(
        frames
            .iter()
            .all(|(kind, _)| *kind != ServeLiveKind::ProxySideNote)
    );

    let mut reopened = fixture.app();
    let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
    result.unwrap();
    assert_eq!(fixture.wire("thread/start").len(), 1);
    let resumes = fixture.wire("thread/resume");
    assert_eq!(resumes.len(), 2);
    assert_eq!(resumes[1]["params"]["threadId"], replacement);
    let steers = fixture.wire("turn/steer");
    assert_eq!(steers.len(), 1);
    assert_eq!(steers[0]["params"]["threadId"], replacement);
    assert_eq!(steers[0]["params"]["input"][0]["text"], NOTE);
    assert_eq!(steers[0]["params"]["clientUserMessageId"], delivery_id);
    let rows = fixture.rows(&reopened);
    let contents: Vec<_> = rows
        .iter()
        .map(|row| row.message.content.as_str().unwrap())
        .collect();
    assert_eq!(
        contents,
        [
            "Previous input",
            prefix,
            INITIAL,
            "Preview 🧭",
            "Continue",
            "Resumed reply",
            NOTE,
            "Accepted note 1",
        ]
    );
    assert_eq!(rows[1].message_id, prefix_id);
    assert_eq!(rows[1].proxy_input_message_id, Some(previous));
    assert_eq!(rows[7].proxy_input_message_id, Some(rows[6].message_id));
    assert_eq!(
        proxy_side_note_message_id(&history, &delivery_id, "user").unwrap(),
        Some(rows[6].message_id)
    );
    assert_eq!(
        frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .count(),
        1
    );
    assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
}

#[test]
fn proxy_unsupported_startup_fails_closed_and_retains_reserved_note() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-legacy");
        let mut app = fixture.app();
        let saved_thread = fs::read_to_string(fixture.root.join("thread-id")).unwrap();
        let cwd = runtime_ctx::effective_cwd().unwrap();
        let identity = identity(&app).unwrap();
        save_proxy_thread(&mut app, &cwd, &identity, Some(&saved_thread)).unwrap();
        let delivery_id = queue(&app.session_history_file, NOTE);
        let attempt = ProxyDeliveryAttempt {
            backend: backend.as_str().to_owned(),
            thread_id: saved_thread,
            turn_id: Some("previous-turn".to_owned()),
            delivery_id: delivery_id.clone(),
            submission_id: (backend == BackendId::TRAECLI)
                .then(|| uuid::Uuid::new_v4().to_string()),
        };
        begin_proxy_delivery_attempt(&app.session_history_file, &attempt).unwrap();

        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert_app_server_compatibility_error(&frames);
        assert!(!fixture.root.join("wire.jsonl").exists());
        let rows = fixture.rows(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].message.content, INITIAL);
        assert_eq!(
            read_proxy_delivery_attempt(&app.session_history_file).unwrap(),
            Some(attempt)
        );
        let notes = list_pending_web_side_notes(&app.session_history_file).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery_id.as_str()));
    }
}

#[test]
fn proxy_traecli_unsupported_startup_preserves_admission_after_a_missing_thread() {
    for resolution in [
        ProxySideNoteResolution::Delivered,
        ProxySideNoteResolution::Discarded,
    ] {
        let fixture = Fixture::new(BackendId::TRAECLI, "serve-steer-missing-receipt");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let (delivery, _) = submit_with_note_after_preview(&mut app);
        let original = fixture.rows(&app);
        let attempt = read_proxy_delivery_attempt(&history).unwrap().unwrap();
        let steers = fixture.wire("turn/steer");
        assert_eq!(steers.len(), 1);
        assert_eq!(
            steers[0]["params"]["submissionId"].as_str(),
            attempt.submission_id.as_deref()
        );
        assert!(attempt.submission_id.is_some());

        let replacement = uuid::Uuid::new_v4().to_string();
        fs::write(fixture.root.join("thread-id"), &replacement).unwrap();
        fs::write(fixture.root.join("exec-fallback"), b"").unwrap();
        fs::write(fixture.root.join("exec-thread-missing"), b"").unwrap();
        let mut reopened = fixture.app();
        let (result, frames) = run(submit_in_mode(
            &mut reopened,
            "Via unsupported CLI",
            true,
            &[],
        ));
        result.unwrap();
        assert_app_server_compatibility_error(&frames);
        assert!(fixture.wire("exec").is_empty());
        let after_unsupported = fixture.rows(&reopened);
        assert_eq!(after_unsupported.len(), 3);
        assert_eq!(after_unsupported[2].message_id, original[1].message_id + 2);
        assert_eq!(after_unsupported[2].message.content, "Via unsupported CLI");
        assert_eq!(
            read_proxy_delivery_attempt(&history).unwrap().as_ref(),
            Some(&attempt)
        );

        fs::remove_file(fixture.root.join("exec-fallback")).unwrap();
        fs::write(fixture.root.join("missing-thread"), b"").unwrap();
        let mut reopened = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut reopened, "Via app-server", true, &[]));
        result.unwrap();
        assert_eq!(
            fixture.wire("thread/resume")[0]["params"]["threadId"],
            attempt.thread_id
        );
        assert_eq!(fixture.wire("thread/start").len(), 2);
        assert_eq!(
            fixture.wire("turn/start")[1]["params"]["input"][0]["text"],
            "Via app-server"
        );
        assert_eq!(fixture.wire("turn/steer"), steers);
        assert!(frames.iter().any(|(kind, text)| {
            *kind == ServeLiveKind::RequestError && text.contains("awaiting delivery confirmation")
        }));
        assert_eq!(fixture.rows(&reopened)[4].message.content, "Resumed reply");
        assert_eq!(
            read_proxy_delivery_attempt(&history).unwrap(),
            Some(attempt)
        );
        let notes = list_pending_web_side_notes(&history).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery.as_str()));

        let reserved = original[1].message_id + 1;
        queue(&history, "New side note");
        resolve_web_proxy_side_note(&history, &delivery, resolution).unwrap();
        run(submit_in_mode(&mut reopened, "Drain queue", true, &[]))
            .0
            .unwrap();
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        let after_resolution = fixture.wire("turn/steer");
        assert_eq!(after_resolution.len(), 2);
        assert_eq!(after_resolution[0], steers[0]);
        assert_eq!(
            after_resolution[1]["params"]["input"][0]["text"],
            "New side note"
        );
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            (resolution == ProxySideNoteResolution::Delivered).then_some(reserved)
        );
        let rows = fixture.rows(&reopened);
        assert_eq!(rows[1].message_id, original[1].message_id);
        if resolution == ProxySideNoteResolution::Delivered {
            assert_eq!(rows[2].message_id, reserved);
            assert_eq!(rows[2].message.content, NOTE);
        }
    }
}

#[test]
fn proxy_unsupported_startup_leaves_unreserved_notes_queued() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-legacy");
        let mut app = fixture.app();
        let delivery_id = queue(&app.session_history_file, NOTE);
        let history = app.session_history_file.clone();
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());

        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert_app_server_compatibility_error(&frames);
        assert!(!fixture.root.join("wire.jsonl").exists());
        let rows = fixture.rows(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].message.content, INITIAL);
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        let notes = list_pending_web_side_notes(&history).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery_id.as_str()));
    }
}

#[test]
fn proxy_unwritten_follow_up_is_released_after_complete_codex_history() {
    for (scenario, held) in [
        ("serve-deferred-unwritten", false),
        ("serve-deferred-unwritten-paginated", false),
        ("serve-deferred-unwritten-partial", true),
        ("serve-deferred-unwritten-acked", false),
        ("serve-deferred-unwritten-acked-partial", true),
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let delivery = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        let history = &app.session_history_file;
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_eq!(fixture.wire("thread/resume").len(), 1);
        if scenario.ends_with("-paginated") {
            assert_eq!(fixture.wire("thread/items/list").len(), 3);
        } else {
            assert_eq!(fixture.wire("thread/read").len(), 2);
        }
        assert_eq!(
            read_proxy_delivery_attempt(history).unwrap().is_some(),
            held
        );
        assert!(
            proxy_side_note_message_id(history, &delivery, "user")
                .unwrap()
                .is_none()
        );
        let notes = list_pending_web_side_notes(history).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery.as_str()));
    }
}

#[test]
fn proxy_skills_context_keeps_full_bodies_resources_and_explicit_orchestration() {
    let skills: Vec<crate::ai::skills::SkillManifest> = serde_json::from_value(json!([
        {
            "name": "review", "description": "Review the entire change.",
            "system_prompt": "Check invariants.",
            "prompt": "Read ${CLAUDE_SKILL_DIR}/guide.md.\n  Keep this indentation."
        },
        {"name": "agent-team", "prompt": "Use your backend's delegation facilities."}
    ]))
    .unwrap();
    let mut skills = skills;
    skills[0].resource_path = Some("/skills/review".to_owned());
    let context = proxy_skill_context(&skills);
    assert!(context.contains("Review the entire change."));
    assert!(
        context.contains(
            "Check invariants.\n\nRead /skills/review/guide.md.\n  Keep this indentation."
        )
    );
    assert!(context.contains("Use your backend's delegation facilities."));
    assert!(
        context.find("## Skill: review").unwrap() < context.find("## Skill: agent-team").unwrap()
    );
    assert_eq!(context.matches("## Skill:").count(), 2);
}

#[test]
fn proxy_skills_tasks_reach_both_backends_with_original_text_images_and_history() {
    for backend in BACKENDS {
        for serve_child in [false, true] {
            let fixture = Fixture::new(backend, "serve-inline-images");
            let mut app = fixture_app(&fixture.root, backend, serve_child);
            let image = fixture.root.join("review.png");
            fs::write(&image, b"review image").unwrap();
            let marker = format!("[[image:{}]]", image.display());
            let raw = format!(
                "  /skills  generate_svg code  检查这个MR\n```rust\n  let x = 1;\n```\n{marker}\n  保留完整指令\t "
            );
            let prompt = if serve_child {
                app.cli.args = vec![raw.clone()];
                assert!(may_handle_serve_prompt(&app).unwrap());
                let prompt = take_pending_serve_prompt(&mut app).unwrap().unwrap();
                assert!(app.cli.args.is_empty());
                prompt
            } else {
                let input::Submission::Proxy(prompt) =
                    input::prepare_submission(&mut app, raw.clone(), true).unwrap()
                else {
                    panic!("expected a proxy skill task");
                };
                prompt
            };
            assert_eq!(prompt, raw);
            assert!(app.forced_skills.is_empty());
            assert!(app.forced_question.is_none());
            let (result, frames) = run(runtime_ctx::SUBAGENT_CWD.scope(
                fixture.root.clone(),
                submit_in_mode(&mut app, &prompt, serve_child, &[]),
            ));
            result.unwrap();
            assert!(
                !frames
                    .iter()
                    .any(|(kind, _)| *kind == ServeLiveKind::RequestError),
                "{frames:?}"
            );
            let starts = fixture.wire("turn/start");
            assert_eq!(starts.len(), 1);
            let inputs = starts[0]["params"]["input"].as_array().unwrap();
            let text = inputs[0]["text"].as_str().unwrap();
            assert!(text.ends_with(&raw.replace(&marker, "")));
            let skills = commands::skills::proxy_task_skills(&raw).unwrap();
            assert_eq!(
                skills
                    .iter()
                    .map(|skill| skill.name.as_str())
                    .collect::<Vec<_>>(),
                ["generate_svg", "code"]
            );
            for skill in &skills {
                assert!(text.contains(&format!("## Skill: {}\n", skill.name)));
                assert!(text.contains(&skill.build_system_prompt()));
            }
            assert_eq!(inputs.len(), 2);
            assert_eq!(inputs[1]["type"], "localImage");
            assert_eq!(inputs[1]["path"], image.to_str().unwrap());
            if serve_child {
                assert_eq!(fixture.rows(&app)[0].message.content, raw);
            } else {
                assert!(fixture.rows(&app).is_empty());
            }
            let (result, frames) = run(runtime_ctx::SUBAGENT_CWD.scope(
                fixture.root.clone(),
                submit_in_mode(&mut app, "Continue without skills", serve_child, &[]),
            ));
            result.unwrap();
            assert!(
                !frames
                    .iter()
                    .any(|(kind, _)| *kind == ServeLiveKind::RequestError),
                "{frames:?}"
            );
            assert_eq!(
                fixture.wire("turn/start")[1]["params"]["input"][0]["text"],
                "Continue without skills"
            );
        }
    }
}

#[test]
fn proxy_inline_images_reach_both_app_servers_in_canonical_order() {
    for backend in BACKENDS {
        for serve_child in [false, true] {
            let fixture = Fixture::new(backend, "serve-inline-images");
            let mut app = fixture_app(&fixture.root, backend, serve_child);
            let cwd = fixture.root.join("workspace");
            fs::create_dir(&cwd).unwrap();
            let assets = assets_dir_for_history(&app.session_history_file);
            fs::create_dir_all(&assets).unwrap();
            let paths = [
                cwd.join("relative.png"),
                cwd.join("absolute image.png"),
                assets.join("paste.png"),
            ];
            for (index, path) in paths.iter().enumerate() {
                fs::write(path, format!("image {index}")).unwrap();
            }
            let alias = cwd.join("absolute alias.png");
            std::os::unix::fs::symlink(&paths[1], &alias).unwrap();
            let raw = format!(
                "Look [[image:./relative.png]]at [[image:{}]]these[[image:paste.png]]",
                alias.display(),
            );
            let prompt = if serve_child {
                raw.clone()
            } else {
                let input::Submission::Proxy(prompt) =
                    input::prepare_submission(&mut app, raw.clone(), true).unwrap()
                else {
                    panic!("expected a terminal proxy submission");
                };
                prompt
            };
            assert_eq!(prompt, raw);
            let (result, frames) = run(runtime_ctx::SUBAGENT_CWD
                .scope(cwd, submit_in_mode(&mut app, &prompt, serve_child, &[])));
            result.unwrap();
            assert!(
                !frames
                    .iter()
                    .any(|(kind, _)| *kind == ServeLiveKind::RequestError),
                "{backend:?}, serve_child={serve_child}: {frames:?}"
            );

            let starts = fixture.wire("turn/start");
            assert_eq!(starts.len(), 1);
            let inputs = starts[0]["params"]["input"].as_array().unwrap();
            assert_eq!(
                inputs[0],
                json!({"type": "text", "text": "Look at these", "text_elements": []})
            );
            assert_eq!(inputs.len(), 1 + paths.len());
            for (index, (image, expected)) in inputs[1..].iter().zip(paths).enumerate() {
                assert_eq!(image["type"], "localImage");
                assert_eq!(
                    Path::new(image["path"].as_str().unwrap()),
                    expected.canonicalize().unwrap()
                );
                assert_eq!(
                    fs::read(fixture.root.join(format!("image-{index}"))).unwrap(),
                    format!("image {index}").as_bytes()
                );
            }
            if serve_child {
                assert_eq!(fixture.rows(&app)[0].message.content, raw);
            }
        }
    }
}

#[test]
fn proxy_explicit_upload_persists_its_capture_and_strips_backend_placeholder() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-upload");
        let mut app = fixture.app();
        let assets = assets_dir_for_history(&app.session_history_file);
        let image = assets.join("attachments/capture/0.png");
        fs::create_dir_all(image.parent().unwrap()).unwrap();
        fs::write(&image, "fixture image").unwrap();
        fs::write(assets.join("shot.png"), "shadow image").unwrap();
        let uploads = [("shot.png".to_owned(), image.clone())];
        let prompt = "Review [[image:shot.png]]";

        run(submit_in_mode(&mut app, prompt, true, &uploads))
            .0
            .unwrap();
        let starts = fixture.wire("turn/start");
        assert_eq!(starts.len(), 1);
        let inputs = starts[0]["params"]["input"].as_array().unwrap();
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs[0]["text"], "Review ");
        assert_eq!(inputs[1]["type"], "localImage");
        assert_eq!(
            Path::new(inputs[1]["path"].as_str().unwrap()),
            image.canonicalize().unwrap()
        );
        let rows = fixture.rows(&app);
        assert_eq!(rows[0].message.content, prompt);
        assert_eq!(
            proxy_input_images(&rows[0].message).unwrap(),
            [ProxyInputImage {
                name: "shot.png".to_owned(),
                asset: "attachments/capture/0.png".to_owned()
            },]
        );
    }
}

const ADJACENT_IMAGE_PROMPT: &str = "Review [[[image:a.png]][image:b.png]] **bold**";
const ADJACENT_IMAGE_TEXT: &str = "Review [[image:b.png]] **bold**";

#[test]
fn proxy_inline_image_adjacent_brackets_use_original_marker_boundaries() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-upload");
    let assets = fixture.root.join("assets");
    let image = fixture.root.join("a.png");
    fs::write(&image, b"fixture image").unwrap();
    let prepare = |prompt| prepare_proxy_input(prompt, &[], &fixture.root, &assets).unwrap();

    let without_b = prepare(ADJACENT_IMAGE_PROMPT);
    assert_eq!(without_b.text, ADJACENT_IMAGE_TEXT);
    assert_eq!(without_b.paths, [image.clone()]);

    fs::write(fixture.root.join("b.png"), b"fixture image").unwrap();
    let with_b = prepare(ADJACENT_IMAGE_PROMPT);
    assert_eq!(with_b.text, ADJACENT_IMAGE_TEXT);
    assert_eq!(with_b.paths, [image.clone()]);

    let prompt =
        "图 [ordinary] [[literal]] [[image:a.png]][[image:./a.png]] **bold** [[image:unfinished";
    let prepared = prepare(prompt);
    assert_eq!(
        prepared.text,
        "图 [ordinary] [[literal]]  **bold** [[image:unfinished"
    );
    assert_eq!(prepared.paths, [image]);
}

#[test]
fn proxy_inline_image_adjacent_brackets_use_app_server_and_keep_original_history() {
    for (scenario, b_exists) in [("serve-upload", true), ("serve-legacy", false)] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let image = fixture.root.join("a.png");
        fs::write(&image, b"fixture image").unwrap();
        if b_exists {
            fs::write(fixture.root.join("b.png"), b"fixture image").unwrap();
        }

        let (result, frames) = run(runtime_ctx::SUBAGENT_CWD.scope(
            fixture.root.clone(),
            submit_in_mode(&mut app, ADJACENT_IMAGE_PROMPT, true, &[]),
        ));
        result.unwrap();
        let rows = fixture.rows(&app);
        assert_eq!(rows[0].message.content, ADJACENT_IMAGE_PROMPT);

        if scenario == "serve-upload" {
            assert!(
                frames
                    .iter()
                    .all(|(kind, _)| *kind != ServeLiveKind::RequestError),
                "{scenario}: {frames:?}"
            );
            let starts = fixture.wire("turn/start");
            assert_eq!(starts.len(), 1);
            let input = starts[0]["params"]["input"].as_array().unwrap();
            assert_eq!(input[0]["text"], ADJACENT_IMAGE_TEXT);
            assert_eq!(input.len(), 2);
            assert_eq!(input[1]["type"], "localImage");
            assert_eq!(input[1]["path"], image.to_str().unwrap());
        } else {
            assert_app_server_compatibility_error(&frames);
            assert!(!fixture.root.join("wire.jsonl").exists());
            assert_eq!(rows.len(), 1);
        }
    }
}

#[test]
fn proxy_inline_images_resolve_from_effective_cwd_and_assets_in_first_reference_order() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-upload");
    let mut app = fixture.app();
    let cwd = fixture.root.join("workspace");
    let assets = assets_dir_for_history(&app.session_history_file);
    let relative = cwd.join("nested/relative image.png");
    let absolute = fixture.root.join("absolute.png");
    let old_asset = assets.join("old.png");
    let bare = cwd.join("bare.png");
    fs::create_dir_all(relative.parent().unwrap()).unwrap();
    fs::create_dir_all(&assets).unwrap();
    for path in [&relative, &absolute, &old_asset, &bare] {
        fs::write(path, "fixture image").unwrap();
    }
    fs::write(assets.join("bare.png"), "shadow asset").unwrap();

    for (invalid, expected_error) in [
        ("Read [[image:nested/missing.png]]", "nested/missing.png"),
        ("Read [[image: ]] [[image:old.png]]", "empty path"),
    ] {
        let (result, frames) = run(runtime_ctx::SUBAGENT_CWD
            .scope(cwd.clone(), submit_in_mode(&mut app, invalid, true, &[])));
        result.unwrap();
        assert!(frames.iter().any(|(kind, detail)| {
            *kind == ServeLiveKind::RequestError && detail.contains(expected_error)
        }));
    }
    assert!(!fixture.root.join("opened").exists());
    assert!(fixture.rows(&app).is_empty());

    let asset_link = assets.join("escape.png");
    std::os::unix::fs::symlink(&absolute, &asset_link).unwrap();
    assert_eq!(
        prepare_proxy_input("[[image:escape.png]]", &[], &cwd, &assets)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied,
    );

    let prompt = format!(
        "Read [[image:{}]] and [[image:old.png]]\n[[image:nested/relative image.png]]\
         [[image:old.png]][[image:./nested/relative image.png]][[image:bare.png]]",
        absolute.display(),
    );
    run(runtime_ctx::SUBAGENT_CWD.scope(cwd, submit_in_mode(&mut app, &prompt, true, &[])))
        .0
        .unwrap();
    let starts = fixture.wire("turn/start");
    let input = starts[0]["params"]["input"].as_array().unwrap();
    assert_eq!(input[0]["text"], "Read  and \n");
    assert_eq!(fixture.rows(&app)[0].message.content, prompt);
    let paths: Vec<_> = input[1..]
        .iter()
        .map(|value| {
            assert_eq!(value["type"], "localImage");
            Path::new(value["path"].as_str().unwrap())
        })
        .collect();
    assert_eq!(paths, [absolute, old_asset, relative, bare]);
}

#[test]
fn proxy_truncate_retries_unconfirmed_side_notes_on_the_new_thread() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-live");
    let mut app = fixture.app();
    let cwd = runtime_ctx::effective_cwd().unwrap();
    let old_thread = uuid::Uuid::new_v4().to_string();
    let identity = identity(&app).unwrap();
    save_proxy_thread(&mut app, &cwd, &identity, Some(&old_thread)).unwrap();
    let history = app.session_history_file.clone();
    append_serve_input(&app, "Earlier confirmed input", identity.backend, &[]).unwrap();
    append_proxy_reply(
        &history,
        None,
        "Earlier answer".into(),
        ProxyReplyMetadata::default(),
    )
    .unwrap();
    let removed = append_serve_input(&app, "Discarded input", identity.backend, &[]).unwrap();
    let ids = ["retry this note", "second note", "third note"]
        .map(|text| queue(&app.session_history_file, text));
    let attempt = ProxyDeliveryAttempt {
        backend: identity.backend.as_str().to_owned(),
        thread_id: old_thread,
        turn_id: Some("discarded-turn".to_owned()),
        delivery_id: ids[0].clone(),
        submission_id: None,
    };
    begin_proxy_delivery_attempt(&history, &attempt).unwrap();
    save_proxy_delivery_reply(
        &history,
        &attempt,
        "Discarded prefix",
        ProxyReplyMetadata {
            input_message_id: Some(removed),
            ..Default::default()
        },
        Value::Null,
    )
    .unwrap();

    truncate_history_messages(&history, 2).unwrap();
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
    app.proxy_mode = None;
    restore_serve_mode(&mut app).unwrap();
    run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();

    assert_eq!(fixture.wire("thread/start").len(), 1);
    assert!(fixture.wire("thread/resume").is_empty());
    let steers = fixture.wire("turn/steer");
    assert_eq!(steers.len(), ids.len());
    for (steer, id) in steers.iter().zip(&ids) {
        assert_eq!(steer["params"]["clientUserMessageId"], id.as_str());
        assert!(
            proxy_side_note_message_id(&history, id, "user")
                .unwrap()
                .is_some()
        );
    }
    let rows = fixture.rows(&app);
    assert_eq!(rows[0].message.content, "Earlier confirmed input");
    assert_eq!(rows[1].message.content, "Earlier answer");
    assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
}

#[test]
fn proxy_stop_interrupts_the_active_turn() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-stop");
        let mut app = fixture.app();
        let cancel = app.cancel_stream.clone();
        run(async {
            let stop = async {
                fixture.wait_for("preview").await;
                cancel.store(true, Ordering::Release);
            };
            let (result, ()) = tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), stop);
            result.unwrap();
        });
        assert_eq!(fixture.wire("turn/interrupt").len(), 1);
        assert_eq!(fixture.wire("turn/start").len(), 1);
        assert_eq!(fixture.rows(&app)[1].message.content, "Preview 🧭");
    }
}

#[test]
fn proxy_steer_auth_error_keeps_the_note_waiting() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-auth");
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert!(
            frames
                .iter()
                .any(|(kind, text)| *kind == ServeLiveKind::RequestError
                    && text.contains("Cannot obtain login state"))
        );
        assert_eq!(fixture.wire("turn/start").len(), 1);
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        let pending = list_pending_web_side_notes(&app.session_history_file).unwrap();
        assert_eq!(pending[0].delivery_id.as_deref(), Some(id.as_str()));
        assert!(
            read_proxy_delivery_attempt(&app.session_history_file)
                .unwrap()
                .is_none()
        );
        assert_eq!(fixture.rows(&app).len(), 2);
    }
}

#[test]
fn proxy_steer_method_rejection_releases_the_queue_for_the_next_prompt() {
    let fixture = Fixture::new(BackendId::TRAECLI, "serve-steer-method-missing");
    let mut app = fixture.app();
    let first = queue(&app.session_history_file, NOTE);
    let history = app.session_history_file.clone();
    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
    result.unwrap();
    assert!(
        frames.iter().any(|(kind, text)| {
            *kind == ServeLiveKind::RequestError && text.contains("-32601")
        })
    );
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    let queued = list_pending_web_side_notes(&history).unwrap();
    assert_eq!(queued.len(), 1);
    assert_eq!(queued[0].delivery_id.as_deref(), Some(first.as_str()));
    assert!(
        proxy_side_note_message_id(&history, &first, "user")
            .unwrap()
            .is_none()
    );

    let later_note = "A later note";
    let second = queue(&app.session_history_file, later_note);
    let mut resumed = fixture.app();
    run(submit_in_mode(&mut resumed, "Continue", true, &[]))
        .0
        .unwrap();
    let starts = fixture.wire("turn/start");
    assert_eq!(starts.len(), 2);
    assert_eq!(starts[1]["params"]["input"][0]["text"], "Continue");
    let steers = fixture.wire("turn/steer");
    assert_eq!(steers.len(), 3);
    assert_eq!(steers[1]["params"]["input"][0]["text"], NOTE);
    assert_eq!(steers[2]["params"]["input"][0]["text"], later_note);
    assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    for id in [first, second] {
        assert!(
            proxy_side_note_message_id(&history, &id, "user")
                .unwrap()
                .is_some()
        );
    }
}

#[test]
fn proxy_codex_history_owns_reply_and_activity_on_each_side_of_the_steer() {
    for scenario in [
        "serve-history-output",
        "serve-disconnect-output",
        "serve-disconnect-output-paginated",
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();

        let rows = fixture.rows(&app);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            contents,
            [
                INITIAL,
                "Preview 🧭\n\nBefore admission",
                NOTE,
                "After steer 🚀",
            ],
            "{scenario}"
        );
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(rows[1].proxy_activity, ["[codex] command: printf preview"]);
        assert_eq!(rows[1].proxy_activity_offsets, Some(vec![10]));
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        assert_eq!(rows[3].proxy_activity, ["[codex] command: printf after"]);
        assert_eq!(rows[3].proxy_activity_offsets, Some(vec![14]));
        assert_eq!(
            proxy_side_note_message_id(&app.session_history_file, &id, "user").unwrap(),
            Some(rows[2].message_id),
        );
        assert!(
            list_pending_web_side_notes(&app.session_history_file)
                .unwrap()
                .is_empty()
        );
        assert_eq!(fixture.wire("turn/steer").len(), 1);
    }
}

#[test]
fn proxy_codex_disconnect_preserves_the_preceding_reply_delta() {
    for scenario in [
        "serve-disconnect-output-delta",
        "serve-disconnect-output-delta-paginated",
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();

        let rows = fixture.rows(&app);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            contents,
            [
                INITIAL,
                "Preview 🧭\n\nBefore admission",
                NOTE,
                "After steer 🚀"
            ],
            "{scenario}"
        );
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(rows[1].proxy_activity_offsets, Some(vec![10]));
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        assert_eq!(
            proxy_side_note_message_id(&app.session_history_file, &id, "user").unwrap(),
            Some(rows[2].message_id)
        );
        assert_eq!(fixture.wire("thread/resume").len(), 1);
    }
}

#[test]
fn proxy_codex_summary_with_note_does_not_assign_the_buffered_suffix() {
    for scenario in [
        "serve-history-output-partial",
        "serve-disconnect-output-partial",
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let (id, frames) = submit_with_note_after_preview(&mut app);

        let rows = fixture.rows(&app);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(contents, [INITIAL, "Preview 🧭"], "{scenario}");
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(rows[1].proxy_activity, ["[codex] command: printf preview"]);
        let history = &app.session_history_file;
        let pending = list_pending_web_side_notes(history).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].delivery_id.as_deref(), Some(id.as_str()));
        assert_eq!(
            read_proxy_delivery_attempt(history)
                .unwrap()
                .unwrap()
                .delivery_id,
            id
        );
        assert_eq!(
            proxy_side_note_message_id(history, &id, "user").unwrap(),
            None
        );
        assert!(frames.iter().any(|(kind, text)| {
            *kind == ServeLiveKind::RequestError && text.contains("awaiting delivery confirmation")
        }));
        assert_eq!(fixture.wire("turn/start").len(), 1);
        assert_eq!(fixture.wire("thread/read").len(), 1);
    }
}

#[test]
fn proxy_codex_recovery_replaces_all_commands_under_the_original_input() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-disconnect-output-command-only");
    let mut app = fixture.app();
    let delivery = queue(&app.session_history_file, NOTE);
    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
    result.unwrap();

    let rows = fixture.rows(&app);
    let contents: Vec<_> = rows
        .iter()
        .map(|row| row.message.content.as_str().unwrap())
        .collect();
    assert_eq!(contents, [INITIAL, "", NOTE, ""]);
    assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
    assert!(rows[1].proxy_activity.is_empty());
    assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
    assert_eq!(rows[3].proxy_activity, ["[codex] command: printf after"]);
    assert_eq!(rows[3].proxy_activity_offsets, Some(vec![0]));

    let preview = frames
        .iter()
        .find(|(kind, _)| *kind == ServeLiveKind::ProxyActivity)
        .unwrap();
    let preview: Value = serde_json::from_str(&preview.1).unwrap();
    assert_eq!(preview["proxy_input_message_id"], rows[0].message_id);
    assert_eq!(preview["text"], rows[3].proxy_activity[0]);
    let notes: Vec<_> = frames
        .iter()
        .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
        .map(|(_, data)| data.parse::<i64>().unwrap())
        .collect();
    assert_eq!(notes, [rows[2].message_id]);
    assert_eq!(
        proxy_side_note_message_id(&app.session_history_file, &delivery, "user").unwrap(),
        Some(rows[2].message_id),
    );
    assert_eq!(fixture.wire("turn/steer").len(), 1);
}

#[test]
fn proxy_codex_recovery_restores_both_replies_after_summary_history() {
    for repeated_summary in [false, true] {
        let fixture = Fixture::new(BackendId::CODEX, "serve-disconnect-output-summary-to-full");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let (delivery, _) = submit_with_note_after_preview(&mut app);
        let prefix = fixture.rows(&app);
        assert_eq!(prefix.len(), 2);
        assert_eq!(prefix[1].message.content, "Preview 🧭");
        assert_eq!(
            prefix[1].proxy_activity,
            ["[codex] command: printf preview"]
        );
        assert_eq!(prefix[1].proxy_activity_offsets, Some(vec![10]));
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            None
        );
        assert_eq!(
            read_proxy_delivery_attempt(&history)
                .unwrap()
                .unwrap()
                .delivery_id,
            delivery
        );
        drop(app);

        fs::write(fixture.root.join("next-submission"), "").unwrap();
        if repeated_summary {
            let mut pending = fixture.app();
            run(submit_in_mode(&mut pending, "Still pending", true, &[]))
                .0
                .unwrap();
            assert_eq!(fixture.rows(&pending)[1].message.content, "Preview 🧭");
            assert_eq!(
                read_proxy_delivery_attempt(&history)
                    .unwrap()
                    .unwrap()
                    .delivery_id,
                delivery
            );
            assert_eq!(list_pending_web_side_notes(&history).unwrap().len(), 1);
            assert_eq!(
                proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
                None
            );
        }
        fs::write(fixture.root.join("full-history"), "").unwrap();
        let mut reopened = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
        result.unwrap();

        let rows = fixture.rows(&reopened);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        let mut expected = vec![INITIAL, "Preview 🧭\n\nBefore admission"];
        if repeated_summary {
            expected.extend(["Still pending", "Resumed reply"]);
        }
        let note_index = expected.len();
        expected.extend([NOTE, "After steer 🚀", "Continue", "Resumed reply"]);
        assert_eq!(contents, expected);
        assert_eq!(rows[1].message_id, prefix[1].message_id);
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(
            rows[1].proxy_activity,
            [
                "[codex] command: printf preview",
                "[codex] command: printf before",
            ]
        );
        assert_eq!(rows[1].proxy_activity_offsets, Some(vec![10, 28]));
        let note = &rows[note_index];
        let following = &rows[note_index + 1];
        assert_eq!(following.proxy_input_message_id, Some(note.message_id));
        assert_eq!(following.proxy_activity, ["[codex] command: printf after"]);
        assert_eq!(following.proxy_activity_offsets, Some(vec![14]));
        let confirmations: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .map(|(_, data)| data.parse::<i64>().unwrap())
            .collect();
        assert_eq!(confirmations, [note.message_id]);
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            Some(note.message_id)
        );
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());

        let (result, frames) = run(submit_in_mode(&mut reopened, "After recovery", true, &[]));
        result.unwrap();
        assert!(
            !frames
                .iter()
                .any(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
        );
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        assert_eq!(
            fixture.wire("thread/read").len(),
            2 + usize::from(repeated_summary)
        );
        let starts = fixture.wire("turn/start");
        let prompts: Vec<_> = starts
            .iter()
            .map(|start| start["params"]["input"][0]["text"].as_str().unwrap())
            .collect();
        let mut expected = vec![INITIAL];
        if repeated_summary {
            expected.push("Still pending");
        }
        expected.extend(["Continue", "After recovery"]);
        assert_eq!(prompts, expected);
    }
}

#[test]
fn proxy_disconnect_reconciles_codex_and_preserves_unconfirmed_traecli() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-disconnect");
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        let (result, _) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        let history = &app.session_history_file;
        if backend == BackendId::CODEX {
            assert_eq!(fixture.wire("thread/resume").len(), 1);
            assert_eq!(fixture.wire("thread/read").len(), 1);
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_some()
            );
            assert!(read_proxy_delivery_attempt(history).unwrap().is_none());
            assert!(list_pending_web_side_notes(history).unwrap().is_empty());
        } else {
            let mut reopened = fixture.app();
            let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
            result.unwrap();
            assert!(
                frames
                    .iter()
                    .any(|(kind, text)| *kind == ServeLiveKind::RequestError
                        && text.contains("awaiting delivery confirmation"))
            );
            let attempt = read_proxy_delivery_attempt(history).unwrap().unwrap();
            assert_eq!(attempt.delivery_id, id);
            assert!(attempt.submission_id.is_some());
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_none()
            );
            assert_eq!(list_pending_web_side_notes(history).unwrap().len(), 1);
            assert_eq!(fixture.wire("thread/resume").len(), 1);
        }
        assert_eq!(fixture.wire("turn/steer").len(), 1);
    }
}

#[test]
fn proxy_traecli_keeps_completed_reply_when_steer_receipt_is_missing() {
    let fixture = Fixture::new(BackendId::TRAECLI, "serve-steer-missing-submission-result");
    let mut app = fixture.app();
    let history = app.session_history_file.clone();
    let (_, frames) = submit_with_note_after_preview(&mut app);
    assert!(frames.iter().any(|(kind, text)| {
        *kind == ServeLiveKind::RequestError
            && text.contains("app-server returned a different submission ID")
    }));
    assert!(
        frames
            .iter()
            .all(|(kind, _)| *kind != ServeLiveKind::ProxySideNote)
    );

    let pending = list_pending_web_side_notes(&history).unwrap();
    assert_eq!(pending.len(), 1);
    let delivery = pending[0].delivery_id.as_deref().unwrap();
    let attempt = read_proxy_delivery_attempt(&history).unwrap().unwrap();
    assert_eq!(attempt.delivery_id, delivery);
    assert!(attempt.submission_id.is_some());
    assert_eq!(
        proxy_side_note_message_id(&history, delivery, "user").unwrap(),
        None
    );

    let original = fixture.rows(&app);
    assert_eq!(original.len(), 2);
    assert_eq!(original[0].message.content, INITIAL);
    assert_eq!(original[1].message.content, "Preview 🧭\n\nFinal");
    assert_eq!(
        original[1].proxy_input_message_id,
        Some(original[0].message_id)
    );
    drop(app);

    let mut reopened = fixture.app();
    let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
    result.unwrap();
    assert!(frames.iter().any(|(kind, text)| {
        *kind == ServeLiveKind::RequestError && text.contains("awaiting delivery confirmation")
    }));
    assert!(
        frames
            .iter()
            .all(|(kind, _)| *kind != ServeLiveKind::ProxySideNote)
    );

    let rows = fixture.rows(&reopened);
    let contents: Vec<_> = rows
        .iter()
        .map(|row| row.message.content.as_str().unwrap())
        .collect();
    assert_eq!(
        contents,
        [INITIAL, "Preview 🧭\n\nFinal", "Continue", "Resumed reply"]
    );
    assert_eq!(rows[1].message_id, original[1].message_id);
    assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
    assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
    let pending = list_pending_web_side_notes(&history).unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].delivery_id.as_deref(), Some(delivery));
    assert_eq!(
        read_proxy_delivery_attempt(&history).unwrap().as_ref(),
        Some(&attempt)
    );
    assert_eq!(
        proxy_side_note_message_id(&history, delivery, "user").unwrap(),
        None
    );

    let starts = fixture.wire("turn/start");
    assert_eq!(starts.len(), 2);
    assert_eq!(starts[0]["params"]["input"][0]["text"], INITIAL);
    assert_eq!(starts[1]["params"]["input"][0]["text"], "Continue");
    let steers = fixture.wire("turn/steer");
    assert_eq!(steers.len(), 1);
    assert_eq!(steers[0]["params"]["input"][0]["text"], NOTE);
    assert_eq!(
        steers[0]["params"]["submissionId"].as_str(),
        attempt.submission_id.as_deref()
    );
    assert_eq!(fixture.wire("thread/resume").len(), 1);
}

#[test]
fn proxy_traecli_missing_thread_keeps_the_note_pending_until_manual_resolution() {
    for resolution in [
        ProxySideNoteResolution::Delivered,
        ProxySideNoteResolution::Discarded,
    ] {
        let fixture = Fixture::new(BackendId::TRAECLI, "serve-steer-missing-receipt");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let (delivery, _) = submit_with_note_after_preview(&mut app);
        let attempt = read_proxy_delivery_attempt(&history).unwrap().unwrap();
        assert_eq!(attempt.delivery_id, delivery);
        let original_steer = fixture.wire("turn/steer");
        assert_eq!(original_steer.len(), 1);
        assert_eq!(original_steer[0]["params"]["input"][0]["text"], NOTE);
        assert_eq!(
            original_steer[0]["params"]["submissionId"].as_str(),
            attempt.submission_id.as_deref()
        );
        let original_reply = fixture.rows(&app)[1].message_id;
        drop(app);

        let replacement = uuid::Uuid::new_v4().to_string();
        fs::write(fixture.root.join("thread-id"), &replacement).unwrap();
        fs::write(fixture.root.join("missing-thread"), b"").unwrap();
        let mut reopened = fixture.app();
        run(submit_in_mode(&mut reopened, "Continue", true, &[]))
            .0
            .unwrap();
        assert_eq!(
            fixture.wire("thread/resume")[0]["params"]["threadId"],
            attempt.thread_id
        );
        assert_eq!(fixture.wire("thread/start").len(), 2);
        assert_eq!(
            fixture.wire("turn/start")[1]["params"]["threadId"],
            replacement
        );
        assert_eq!(fixture.wire("turn/steer"), original_steer);
        assert_eq!(
            read_proxy_delivery_attempt(&history).unwrap(),
            Some(attempt)
        );
        let notes = list_pending_web_side_notes(&history).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery.as_str()));
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            None
        );
        drop(reopened);

        let next = queue(&history, "New side note");
        resolve_web_proxy_side_note(&history, &delivery, resolution).unwrap();
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        let mut reopened = fixture.app();
        run(submit_in_mode(&mut reopened, "Drain queue", true, &[]))
            .0
            .unwrap();
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        let steers = fixture.wire("turn/steer");
        assert_eq!(steers.len(), 2);
        assert_eq!(steers[0], original_steer[0]);
        assert_eq!(steers[1]["params"]["threadId"], replacement);
        assert_eq!(steers[1]["params"]["input"][0]["text"], "New side note");
        assert_eq!(fixture.wire("turn/start").len(), 3);
        assert_eq!(fixture.wire("thread/start").len(), 2);
        let rows = fixture.rows(&reopened);
        assert_eq!(rows[1].message_id, original_reply);
        assert_eq!(rows[1].message.content, "Preview 🧭\n\nFinal");
        let resolved = usize::from(resolution == ProxySideNoteResolution::Delivered);
        assert_eq!(rows[3 + resolved].message.content, "Resumed reply");
        assert_eq!(
            rows.iter()
                .filter(|row| row.message.content == NOTE)
                .count(),
            resolved
        );
        let next_id = proxy_side_note_message_id(&history, &next, "user")
            .unwrap()
            .unwrap();
        assert_eq!(rows.last().unwrap().proxy_input_message_id, Some(next_id));
    }
}

#[test]
fn proxy_traecli_manual_resolution_unblocks_the_queue_without_readmitting_the_original() {
    for (scenario, resolution) in [
        (
            "serve-steer-missing-receipt",
            ProxySideNoteResolution::Delivered,
        ),
        (
            "serve-steer-missing-submission-result",
            ProxySideNoteResolution::Discarded,
        ),
    ] {
        let fixture = Fixture::new(BackendId::TRAECLI, scenario);
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let (delivery, _) = submit_with_note_after_preview(&mut app);
        let queue_file = side_note_file(&history, None);
        let stale_queue = fs::read(&queue_file).unwrap();
        drop(app);

        let mut reopened = fixture.app();
        run(submit_in_mode(&mut reopened, "Continue", true, &[]))
            .0
            .unwrap();
        let before = fixture.rows(&reopened);
        assert_eq!(before.len(), 4);
        assert_eq!(before[2].message.content, "Continue");
        assert_eq!(before[3].message.content, "Resumed reply");
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        assert_eq!(
            read_proxy_delivery_attempt(&history)
                .unwrap()
                .unwrap()
                .delivery_id,
            delivery
        );
        resolve_web_proxy_side_note(&history, &delivery, resolution).unwrap();
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());

        // Simulate a crash after SQLite commit and before the JSONL acknowledgement.
        fs::write(queue_file, stale_queue).unwrap();
        resolve_web_proxy_side_note(&history, &delivery, resolution).unwrap();
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        let next = queue(&history, "New side note");
        let (result, frames) = run(submit_in_mode(&mut reopened, "Drain queue", true, &[]));
        result.unwrap();
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        let steers = fixture.wire("turn/steer");
        assert_eq!(steers.len(), 2);
        assert_eq!(steers[0]["params"]["input"][0]["text"], NOTE);
        assert_eq!(steers[1]["params"]["input"][0]["text"], "New side note");
        let starts = fixture.wire("turn/start");
        let prompts: Vec<_> = starts
            .iter()
            .map(|start| start["params"]["input"][0]["text"].as_str().unwrap())
            .collect();
        assert_eq!(prompts, [INITIAL, "Continue", "Drain queue"]);

        let rows = fixture.rows(&reopened);
        let delivered = resolution == ProxySideNoteResolution::Delivered;
        let later_input = 2 + usize::from(delivered);
        if delivered {
            assert_eq!(rows[2].message.content, NOTE);
            assert_eq!(
                proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
                Some(rows[2].message_id)
            );
        }
        for (actual, prior) in rows[..2]
            .iter()
            .chain(&rows[later_input..later_input + 2])
            .zip(&before)
        {
            assert_eq!(actual.message_id, prior.message_id);
            assert_eq!(actual.message, prior.message);
            assert_eq!(actual.proxy_input_message_id, prior.proxy_input_message_id);
        }
        assert_eq!(rows[1].message.content, "Preview 🧭\n\nFinal");
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(
            rows[later_input + 1].proxy_input_message_id,
            Some(rows[later_input].message_id)
        );
        assert_eq!(
            rows.iter()
                .filter(|row| row.message.content == NOTE)
                .count(),
            usize::from(delivered)
        );
        let next_id = proxy_side_note_message_id(&history, &next, "user")
            .unwrap()
            .unwrap();
        let note_frames: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .map(|(_, payload)| payload.as_str())
            .collect();
        assert_eq!(note_frames, [next_id.to_string()]);
        assert_eq!(rows.last().unwrap().proxy_input_message_id, Some(next_id));
    }
}

#[test]
fn proxy_deferred_turn_disconnect_uses_the_same_delivery_recovery() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-deferred-disconnect");
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        let history = &app.session_history_file;
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        if backend == BackendId::CODEX {
            assert_eq!(fixture.wire("thread/read").len(), 2);
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_some()
            );
            assert!(list_pending_web_side_notes(history).unwrap().is_empty());
            assert!(read_proxy_delivery_attempt(history).unwrap().is_none());
        } else {
            let attempt = read_proxy_delivery_attempt(history).unwrap().unwrap();
            assert_eq!(attempt.delivery_id, id);
            assert!(attempt.turn_id.is_none());
            assert!(attempt.submission_id.is_some());
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_none()
            );
        }
    }
}

#[test]
fn proxy_restart_recovers_a_codex_note_before_starting_a_new_turn() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-reopen");
    let mut app = fixture.app();
    let delivery = queue(&app.session_history_file, NOTE);
    run(async {
        tokio::select! {
            _ = submit_in_mode(&mut app, INITIAL, true, &[]) => panic!("turn unexpectedly completed"),
            _ = fixture.wait_for("submitted") => {},
        }
    });
    assert!(
        read_proxy_delivery_attempt(&app.session_history_file)
            .unwrap()
            .is_some()
    );
    let mut reopened = fixture.app();
    run(submit_in_mode(&mut reopened, "Continue", true, &[]))
        .0
        .unwrap();
    let rows = fixture.rows(&reopened);
    let text: Vec<_> = rows
        .iter()
        .map(|r| r.message.content.as_str().unwrap())
        .collect();
    assert_eq!(text, [INITIAL, NOTE, "Continue", "Resumed reply"]);
    assert_eq!(fixture.wire("turn/steer").len(), 1);
    assert_eq!(fixture.wire("thread/resume").len(), 1);
    assert_eq!(
        proxy_side_note_message_id(&reopened.session_history_file, &delivery, "user").unwrap(),
        Some(rows[1].message_id),
    );
    assert!(
        list_pending_web_side_notes(&reopened.session_history_file)
            .unwrap()
            .is_empty()
    );
}
