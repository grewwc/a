use std::{ffi::OsString, fs, os::unix::fs::PermissionsExt, path::PathBuf};

use aios_kernel::primitives::LlmUsageReceipt;
use serde_json::{Value, json};
use tokio::runtime::Runtime;

use crate::ai::{
    background::ServeLiveKind,
    confirmation::{inherit_worker_confirmation, with_worker_confirmations},
    driver::runtime_ctx::{DRIVER_CTX, DriverContext, SUBAGENT_TASK_ID, SubagentPhaseSlot},
    middleware::test_util::test_app,
    request::LlmUsageAccount,
    serve_confirm::{TestConfirmationChannel, with_test_confirmation_channel},
    tools::storage::token_usage_store,
};

use super::super::super::backend::{
    BackendFuture, BackendSandbox, Events, Outcome, RunContext,
    external_backend_test_support::isolate_dispatch_test,
};
use super::*;

const TEST_TIMEOUT: Duration = Duration::from_secs(12);
const BACKENDS: [BackendId; 2] = [BackendId::CODEX, BackendId::TRAECLI];

struct Fixture {
    backend: BackendId,
    root: PathBuf,
    id: String,
    thread: String,
    binary_env: &'static str,
    previous_binary: Option<OsString>,
}

impl Fixture {
    fn new(backend: BackendId, scenario: &str) -> Self {
        let id = format!(
            "worker-{}-{}",
            backend.as_str(),
            uuid::Uuid::new_v4().simple()
        );
        let root = std::env::temp_dir().canonicalize().unwrap().join(&id);
        let thread = uuid::Uuid::new_v4().to_string();
        fs::create_dir_all(root.join("working dir")).unwrap();
        fs::create_dir(root.join("extra root")).unwrap();
        fs::write(root.join("thread-id"), &thread).unwrap();
        fs::write(root.join("input.png"), "fixture").unwrap();
        fs::write(
            root.join("fake_server.py"),
            include_str!("../../app_server/fake_server.py"),
        )
        .unwrap();
        let binary = root.join(backend.as_str());
        fs::write(
            &binary,
            format!(
                r#"#!/bin/sh
fixture_dir=$(dirname "$0")
APP_SERVER_FIXTURE_ENV=inherited exec python3 -I -u "$fixture_dir/fake_server.py" {} {scenario} "$fixture_dir" "$@"
"#,
                backend.as_str(),
            ),
        )
        .unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        let binary_env = backend
            .resolve()
            .descriptor()
            .model_discovery
            .unwrap()
            .binary_env;
        let previous_binary = std::env::var_os(binary_env);
        // Each test with a binary override runs in an isolated test process.
        unsafe { std::env::set_var(binary_env, binary) };
        Self {
            backend,
            root,
            id,
            thread,
            binary_env,
            previous_binary,
        }
    }

    fn spec(&self, sandbox: Option<BackendSandbox>) -> ExternalSubagentSpec {
        ExternalSubagentSpec {
            prompt: "Do the task.".to_owned(),
            cwd: self.root.join("working dir"),
            workspace_allowed: true,
            agent_team_mode: true,
            parent_history: Some(self.root.join("parent.sqlite")),
            backend_sandbox: sandbox,
            model: Some("worker-model".to_owned()),
            skills: Some("Inherited instructions.".to_owned()),
            agent_prompt: None,
            resume_session: None,
            side_note_files: Vec::new(),
            reasoning_effort: Some("high".to_owned()),
            image_files: vec![self.root.join("input.png").to_str().unwrap().to_owned()],
            session_history_file: Some(self.root.join("history.sqlite")),
            phase_slot: None,
        }
    }

    fn run(
        &self,
        spec: ExternalSubagentSpec,
        cancel: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
        phase_slot: Option<SubagentPhaseSlot>,
        bill_usage: bool,
    ) -> BackendFuture<'static, Outcome> {
        let mut app = test_app();
        app.config.history_file = self.root.join("history.sqlite");
        app.session_history_file = self.root.join("parent.sqlite");
        app.session_id = self.id.clone();
        app.cli.add_dirs.push(self.root.join("extra root"));
        app.shutdown = shutdown;
        let usage_account =
            bill_usage.then(|| LlmUsageAccount::capture_for_sync_external(&app.os).unwrap());
        let context = DriverContext::from_app_snapshot(
            &app,
            Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        let backend = self.backend.resolve();
        Box::pin(DRIVER_CTX.scope(
            context,
            SUBAGENT_TASK_ID.scope(self.id.clone(), async move {
                let events = Events {
                    phase_slot,
                    usage_account,
                    ..Events::default()
                };
                backend
                    .run(RunContext::External(spec), events, cancel)
                    .await
            }),
        ))
    }

    fn wire(&self) -> Vec<Value> {
        fs::read_to_string(self.root.join("wire.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn decisions(&self) -> Vec<String> {
        self.wire()
            .iter()
            .filter_map(|frame| frame["result"]["decision"].as_str().map(str::to_owned))
            .collect()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe {
            if let Some(previous) = &self.previous_binary {
                std::env::set_var(self.binary_env, previous);
            } else {
                std::env::remove_var(self.binary_env);
            }
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn run_fixture_test(test_name: &str, test: impl FnOnce(&Runtime)) {
    let (_, test_name) = test_name.split_once("::").unwrap();
    if isolate_dispatch_test(test_name) {
        return;
    }
    let _env = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    test(&runtime);
}

async fn frame(channel: &mut TestConfirmationChannel, expected: ServeLiveKind) -> Value {
    let (kind, payload) = channel.frames.recv().await.unwrap();
    assert_eq!(kind, expected);
    serde_json::from_str(&payload).unwrap()
}

#[test]
fn external_worker_approval_serializes_serve_replies_and_preserves_results() {
    run_fixture_test(
        concat!(
            module_path!(),
            "::external_worker_approval_serializes_serve_replies_and_preserves_results"
        ),
        |runtime| {
            with_test_confirmation_channel(|mut channel| {
                runtime.block_on(async {
                timeout(TEST_TIMEOUT, with_worker_confirmations(false, Arc::default(), async {
                    let codex = Fixture::new(BackendId::CODEX, "worker-approval");
                    let trae = Fixture::new(BackendId::TRAECLI, "worker-approval");
                    token_usage_store::set_serve_db_path(codex.root.join("usage.sqlite"));
                    let drain = token_usage_store::drain_lock();
                    let jobs = [&codex, &trae].into_iter()
                        .zip([BackendSandbox::WorkspaceWrite, BackendSandbox::ReadOnly])
                        .map(|(fixture, sandbox)| {
                            let phase = runtime_ctx::new_subagent_progress_slot();
                            let job = fixture.run(fixture.spec(Some(sandbox)), Arc::default(), Arc::default(), Some(phase.clone()), true);
                            (fixture, phase, tokio::spawn(inherit_worker_confirmation(job)))
                        }).collect::<Vec<_>>();

                    let mut previous = None;
                    for step in 0..6 {
                        let request = frame(&mut channel, ServeLiveKind::ConfirmRequest).await;
                        let id = request["id"].as_u64().unwrap();
                        let prompt = request["prompt"].as_str().unwrap();
                        assert!(prompt.contains(&codex.id) || prompt.contains(&trae.id), "{prompt}");
                        if step == 0 {
                            while ![&codex, &trae].iter().all(|fixture| fixture.root.join("awaiting-approval").exists()) {
                                tokio::time::sleep(Duration::from_millis(5)).await;
                            }
                            assert!(timeout(Duration::from_millis(100), channel.frames.recv()).await.is_err());
                        }
                        if let Some(previous) = previous {
                            channel.reply(previous, Some("yes"));
                        }
                        let answer = if prompt.contains("printf worker") {
                            Some("yes")
                        } else if prompt.contains("fixture.txt") {
                            Some("no")
                        } else {
                            assert!(prompt.contains("printf second"), "{prompt}");
                            None
                        };
                        channel.reply(id, answer);
                        assert_eq!(frame(&mut channel, ServeLiveKind::ConfirmDone).await["id"], id);
                        previous = Some(id);
                    }
                    for (fixture, phase, job) in jobs {
                        let outcome = job.await.unwrap();
                        assert_eq!(outcome.execution_error, None);
                        assert_eq!(outcome.backend_session.as_deref(), Some(fixture.thread.as_str()));
                        assert_eq!(outcome.validation_body, "Worker final");
                        assert_eq!(outcome.parent_payload, "[Subagent message 1/2]\nWorker report\n\n[Subagent message 2/2]\nWorker final");
                        assert_eq!(outcome.progress, format!("{} turns 1", fixture.backend.as_str()));
                        let snapshot = runtime_ctx::subagent_progress_state_snapshot(&phase).unwrap();
                        assert_eq!(snapshot.checkpoint_summary.as_deref(), Some("Saved work"));
                        assert_eq!(snapshot.checkpoint_excerpt.as_deref(), Some("fixture evidence"));
                        let wire = fixture.wire();
                        assert_eq!(wire[0]["method"], "initialize");
                        let expected = if fixture.backend == BackendId::CODEX {
                            Some(json!({"experimentalApi": true, "requiredHumanApproval": true}))
                        } else {
                            None
                        };
                        assert_eq!(wire[0]["params"].get("capabilities"), expected.as_ref());
                        assert_eq!(fixture.decisions(), ["accept", "decline", "cancel"]);
                        let receipt = LlmUsageReceipt {
                            backend: fixture.backend.as_str(), thread_id: fixture.thread.clone(), turn_id: "active-turn".to_owned(),
                        };
                        assert_eq!(token_usage_store::inflight_total_for_test(&receipt), Some(10));
                    }
                    drop(drain);
                    crate::ai::tools::task_tools::flush_pending_usage_settlements(
                        std::time::Instant::now() + Duration::from_secs(4), false,
                    ).unwrap();
                })).await.unwrap();
            })
            });
        },
    );
}

#[test]
fn external_worker_approval_fails_closed_and_preserves_recorded_continuations() {
    run_fixture_test(
        concat!(
            module_path!(),
            "::external_worker_approval_fails_closed_and_preserves_recorded_continuations"
        ),
        |runtime| {
            runtime.block_on(async {
                timeout(TEST_TIMEOUT, async {
                    for backend in BACKENDS {
                        let fixture = Fixture::new(backend, "worker-single");
                        let mut spec = fixture.spec(Some(BackendSandbox::WorkspaceWrite));
                        let outcome = fixture
                            .run(spec.clone(), Arc::default(), Arc::default(), None, false)
                            .await;
                        assert_eq!(outcome.execution_error, None);
                        assert_eq!(
                            outcome.backend_session.as_deref(),
                            Some(fixture.thread.as_str())
                        );
                        let note = fixture.root.join("queued-note.jsonl");
                        fs::write(&note, "deferred task side-note").unwrap();
                        spec.resume_session = outcome.backend_session;
                        spec.backend_sandbox = None;
                        spec.cwd = fixture.root.join("extra root");
                        spec.side_note_files.push(note.clone());
                        let cwd = spec.cwd.clone();
                        let outcome = fixture
                            .run(spec, Arc::default(), Arc::default(), None, false)
                            .await;
                        assert_eq!(outcome.execution_error, None);
                        assert_eq!(outcome.validation_body, "Worker final");
                        assert!(!note.exists());
                        let resume = fixture
                            .wire()
                            .into_iter()
                            .find(|value| value["method"] == "thread/resume")
                            .unwrap();
                        assert_eq!(resume["params"]["sandbox"], "workspace-write");
                        let expected_cwd = (backend == BackendId::CODEX).then(|| {
                            fixture
                                .root
                                .join("working dir")
                                .to_str()
                                .unwrap()
                                .to_owned()
                        });
                        assert_eq!(
                            resume["params"]["cwd"].as_str(),
                            expected_cwd.as_deref(),
                            "{cwd:?}"
                        );
                        assert_eq!(fixture.decisions(), ["decline", "decline"]);
                    }
                })
                .await
                .unwrap();
            });
        },
    );
}

#[test]
fn external_worker_approval_requires_app_server_and_keeps_ordinary_exec() {
    run_fixture_test(
        concat!(
            module_path!(),
            "::external_worker_approval_requires_app_server_and_keeps_ordinary_exec"
        ),
        |runtime| {
            runtime.block_on(async {
                timeout(TEST_TIMEOUT, async {
                    for backend in BACKENDS {
                        let fixture = Fixture::new(backend, "worker-unsupported");
                        let mut spec = fixture.spec(None);
                        let outcome = fixture
                            .run(spec.clone(), Arc::default(), Arc::default(), None, false)
                            .await;
                        let error = outcome.execution_error.unwrap();
                        assert!(
                            error.contains("requires a CLI version with app-server support"),
                            "{error}"
                        );
                        assert!(fixture.wire().is_empty());
                        spec.agent_team_mode = false;
                        let outcome = fixture
                            .run(spec, Arc::default(), Arc::default(), None, false)
                            .await;
                        assert_eq!(outcome.execution_error, None);
                        assert_eq!(outcome.validation_body, "Legacy reply");
                        assert_eq!(fixture.wire().len(), 1);
                        assert_eq!(fixture.wire()[0]["method"], "exec");
                    }
                })
                .await
                .unwrap();
            });
        },
    );
}

#[test]
fn external_worker_approval_closes_on_stop_shutdown_and_disconnect() {
    run_fixture_test(
        concat!(
            module_path!(),
            "::external_worker_approval_closes_on_stop_shutdown_and_disconnect"
        ),
        |runtime| {
            for mode in [
                "stop",
                "timeout",
                "shutdown",
                "backend disconnect",
                "Serve disconnect",
            ] {
                with_test_confirmation_channel(|mut channel| {
                    runtime.block_on(async {
                        timeout(
                            TEST_TIMEOUT,
                            with_worker_confirmations(false, Arc::default(), async {
                                let backend = if mode == "stop" {
                                    BackendId::CODEX
                                } else {
                                    BackendId::TRAECLI
                                };
                                let scenario = if mode == "backend disconnect" {
                                    "worker-disconnect"
                                } else {
                                    "worker-single"
                                };
                                let fixture = Fixture::new(backend, scenario);
                                let cancel: Arc<AtomicBool> = Arc::default();
                                let shutdown: Arc<AtomicBool> = Arc::default();
                                let phase = runtime_ctx::new_subagent_progress_slot();
                                let job = tokio::spawn(inherit_worker_confirmation(fixture.run(
                                    fixture.spec(Some(BackendSandbox::ReadOnly)),
                                    cancel.clone(),
                                    shutdown.clone(),
                                    Some(phase),
                                    false,
                                )));
                                let request =
                                    frame(&mut channel, ServeLiveKind::ConfirmRequest).await;
                                let id = request["id"].as_u64().unwrap();
                                match mode {
                                    "stop" => cancel.store(true, Ordering::Release),
                                    "timeout" => {
                                        cancel.store(true, Ordering::Release);
                                        job.abort();
                                    }
                                    "shutdown" => shutdown.store(true, Ordering::Release),
                                    "backend disconnect" => {
                                        fs::write(fixture.root.join("release-approval"), "")
                                            .unwrap()
                                    }
                                    _ => channel.close(),
                                }
                                assert_eq!(
                                    frame(&mut channel, ServeLiveKind::ConfirmDone).await["id"],
                                    id
                                );
                                channel.reply(id, Some("yes"));
                                let result = job.await;
                                if mode == "timeout" {
                                    assert!(result.unwrap_err().is_cancelled());
                                    assert!(
                                        !fixture
                                            .decisions()
                                            .iter()
                                            .any(|decision| decision == "accept")
                                    );
                                    return;
                                }
                                let outcome = result.unwrap();
                                if mode == "Serve disconnect" {
                                    assert_eq!(outcome.execution_error, None);
                                    assert_eq!(fixture.decisions(), ["cancel"]);
                                } else {
                                    let error = outcome.execution_error.unwrap();
                                    let expected = if mode == "backend disconnect" {
                                        "app-server transport"
                                    } else {
                                        "subagent cancelled"
                                    };
                                    assert!(error.contains(expected), "{mode}: {error}");
                                    assert!(outcome.parent_payload.contains("fixture evidence"));
                                    assert!(
                                        !fixture
                                            .decisions()
                                            .iter()
                                            .any(|decision| decision == "accept")
                                    );
                                }
                            }),
                        )
                        .await
                        .unwrap();
                    })
                });
            }
        },
    );
}

#[test]
fn external_worker_approval_drains_stop_evidence_after_interrupt_and_waiter_abort() {
    run_fixture_test(
        concat!(
            module_path!(),
            "::external_worker_approval_drains_stop_evidence_after_interrupt_and_waiter_abort"
        ),
        |runtime| {
            with_test_confirmation_channel(|mut channel| {
                runtime.block_on(async {
                    let run = async {
                        let fixtures = [
                            (Fixture::new(BackendId::CODEX, "worker-stop-drain"), false),
                            (
                                Fixture::new(BackendId::TRAECLI, "worker-stop-stalled"),
                                true,
                            ),
                        ];
                        token_usage_store::set_serve_db_path(
                            fixtures[0].0.root.join("usage.sqlite"),
                        );
                        let drain = token_usage_store::drain_lock();
                        for (fixture, abort_waiter) in &fixtures {
                            let cancel: Arc<AtomicBool> = Arc::default();
                            let phase = runtime_ctx::new_subagent_progress_slot();
                            let job = tokio::spawn(inherit_worker_confirmation(fixture.run(
                                fixture.spec(Some(BackendSandbox::ReadOnly)),
                                cancel.clone(),
                                Arc::default(),
                                Some(phase.clone()),
                                true,
                            )));
                            let id = frame(&mut channel, ServeLiveKind::ConfirmRequest).await["id"]
                                .as_u64()
                                .unwrap();

                            cancel.store(true, Ordering::Release);
                            if *abort_waiter {
                                job.abort();
                                assert!(job.await.unwrap_err().is_cancelled());
                                // The scheduler takes its terminal snapshot only after this wait.
                                // The runner must finish even on a single-threaded caller runtime.
                                let (finished, drained) = std::sync::mpsc::sync_channel(1);
                                let (backend, task_id) = (fixture.backend, fixture.id.clone());
                                std::thread::spawn(move || {
                                    backend_session::wait_for_backend_run(backend, &task_id);
                                    let _ = finished.send(());
                                });
                                drained.recv_timeout(Duration::from_secs(3)).unwrap();
                            } else {
                                let outcome = job.await.unwrap();
                                assert!(
                                    outcome
                                        .execution_error
                                        .unwrap()
                                        .contains("subagent cancelled")
                                );
                                assert_eq!(outcome.validation_body, "Queued worker report");
                            }
                            assert_eq!(
                                frame(&mut channel, ServeLiveKind::ConfirmDone).await["id"],
                                id
                            );
                            assert!(channel.frames.try_recv().is_err());

                            let payload =
                                runtime_ctx::subagent_partial_evidence_payload(&phase).unwrap();
                            assert!(payload.contains("Queued worker report"), "{payload}");
                            assert!(payload.contains("queued checkpoint"), "{payload}");
                            let snapshot =
                                runtime_ctx::subagent_progress_state_snapshot(&phase).unwrap();
                            assert_eq!(
                                snapshot.checkpoint_summary.as_deref(),
                                Some("Saved during stop")
                            );
                            assert_eq!(snapshot.checkpoint_revision, 2);
                            assert_eq!(
                                snapshot
                                    .timeline
                                    .iter()
                                    .filter(|event| event.summary == "turn finished")
                                    .count(),
                                usize::from(!abort_waiter)
                            );
                            let wire = fixture.wire();
                            assert_eq!(
                                wire.iter()
                                    .filter(|frame| frame["method"] == "turn/interrupt")
                                    .count(),
                                1
                            );
                            assert!(
                                fixture
                                    .decisions()
                                    .iter()
                                    .all(|decision| decision == "cancel")
                            );

                            let receipt = LlmUsageReceipt {
                                backend: fixture.backend.as_str(),
                                thread_id: fixture.thread.clone(),
                                turn_id: "active-turn".to_owned(),
                            };
                            assert_eq!(
                                token_usage_store::inflight_total_for_test(&receipt),
                                Some(10)
                            );
                        }
                        drop(drain);
                        crate::ai::tools::task_tools::flush_pending_usage_settlements(
                            std::time::Instant::now() + Duration::from_secs(4),
                            false,
                        )
                        .unwrap();
                    };
                    with_worker_confirmations(false, Arc::default(), timeout(TEST_TIMEOUT, run))
                        .await
                        .unwrap();
                });
            });
        },
    );
}
