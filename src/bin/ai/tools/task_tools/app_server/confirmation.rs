//! Approval forwarding for a live external CLI turn.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use serde_json::{Value, json};
use tokio::task::JoinHandle;

use super::{
    AppServer, AppServerError, ConfirmationChannel,
    rpc::{ApprovalHandler, PendingApproval},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ApprovalKind {
    Command,
    FileChange,
    Permissions,
    LegacyCommand,
    LegacyFileChange,
}

#[derive(Clone, Copy)]
enum Decision {
    Accept,
    Decline,
    Cancel,
}

impl From<Option<bool>> for Decision {
    fn from(answer: Option<bool>) -> Self {
        match answer {
            Some(true) => Self::Accept,
            Some(false) => Self::Decline,
            None => Self::Cancel,
        }
    }
}

impl ApprovalKind {
    pub(super) fn from_method(method: &str) -> Option<Self> {
        Some(match method {
            "item/commandExecution/requestApproval" => Self::Command,
            "item/fileChange/requestApproval" => Self::FileChange,
            "item/permissions/requestApproval" => Self::Permissions,
            "execCommandApproval" => Self::LegacyCommand,
            "applyPatchApproval" => Self::LegacyFileChange,
            _ => return None,
        })
    }

    pub(super) fn request_turn(self, params: &Value) -> (Option<&str>, Option<&str>) {
        match self {
            Self::LegacyCommand | Self::LegacyFileChange => {
                (params["conversationId"].as_str(), None)
            }
            _ => match params["turnId"].as_str().filter(|id| !id.is_empty()) {
                Some(turn) => (params["threadId"].as_str(), Some(turn)),
                None => (None, None),
            },
        }
    }

    pub(super) fn decline(self) -> Value {
        self.response(&Value::Null, Decision::Decline)
    }

    fn response(self, params: &Value, decision: Decision) -> Value {
        match self {
            Self::Command | Self::FileChange => json!({"decision": match decision {
                Decision::Accept => "accept",
                Decision::Decline => "decline",
                Decision::Cancel => "cancel",
            }}),
            Self::LegacyCommand | Self::LegacyFileChange => json!({"decision": match decision {
                Decision::Accept => json!("approved"),
                Decision::Decline => json!({"denied": {"rejection": "No approval was granted"}}),
                Decision::Cancel => json!("abort"),
            }}),
            Self::Permissions => {
                let mut permissions = serde_json::Map::new();
                if matches!(decision, Decision::Accept) {
                    for name in ["network", "fileSystem"] {
                        let requested = &params["permissions"][name];
                        if requested.is_object() {
                            permissions.insert(name.to_owned(), requested.clone());
                        }
                    }
                }
                json!({"permissions": permissions, "scope": "turn"})
            }
        }
    }

    fn prompt(self, params: &Value, file_changes: Option<&str>, source: &str) -> String {
        let operation = match self {
            Self::Command if params["kind"] == "writeStdin" => "writing to command stdin",
            Self::Command | Self::LegacyCommand => "command execution",
            Self::FileChange | Self::LegacyFileChange => "file changes",
            Self::Permissions => "additional permissions",
        };
        let mut prompt = format!("\n[{source}] Approve {operation}?\n");
        match self {
            Self::Command | Self::LegacyCommand => {
                append_field(&mut prompt, "Command", &params["command"]);
                if params["command"].is_null() {
                    append_field(&mut prompt, "Command actions", &params["commandActions"]);
                }
                append_field(
                    &mut prompt,
                    "Network access",
                    &params["networkApprovalContext"],
                );
                append_field(
                    &mut prompt,
                    "Additional permissions",
                    &params["additionalPermissions"],
                );
            }
            Self::FileChange | Self::LegacyFileChange => {
                let inline_changes = describe_file_changes(&params["fileChanges"])
                    .or_else(|| describe_file_changes(&params["changes"]));
                if let Some(changes) = inline_changes.as_deref().or(file_changes) {
                    prompt.push_str(changes);
                }
                append_field(&mut prompt, "Grant root", &params["grantRoot"]);
            }
            Self::Permissions => append_field(&mut prompt, "Permissions", &params["permissions"]),
        }
        append_field(&mut prompt, "Working directory", &params["cwd"]);
        append_field(&mut prompt, "Reason", &params["reason"]);
        append_field(&mut prompt, "Item", &params["itemId"]);
        prompt
    }
}

fn append_field(prompt: &mut String, label: &str, value: &Value) {
    if value.is_null() {
        return;
    }
    prompt.push_str(label);
    prompt.push_str(": ");
    match value {
        Value::String(text) if !text.chars().any(char::is_control) => prompt.push_str(text),
        _ => prompt.push_str(&value.to_string()),
    }
    prompt.push('\n');
}

pub(super) fn describe_file_changes(changes: &Value) -> Option<String> {
    fn append(description: &mut String, path: &Value, kind: &Value) {
        append_field(description, "File", path);
        append_field(description, "Change", &kind["type"]);
        append_field(description, "Move to", &kind["move_path"]);
    }

    let mut description = String::new();
    match changes {
        Value::Object(changes) => {
            for (path, change) in changes {
                append(&mut description, &json!(path), change);
            }
        }
        Value::Array(changes) => {
            for change in changes {
                append(&mut description, &change["path"], &change["kind"]);
            }
        }
        _ => return None,
    }
    (!description.is_empty()).then_some(description)
}

pub(super) fn decline_server_request(method: &str) -> Option<Value> {
    if let Some(kind) = ApprovalKind::from_method(method) {
        return Some(kind.decline());
    }
    // Structured requests have their own response schemas.
    match method {
        "mcpServer/elicitation/request" => Some(json!({"action": "decline"})),
        "item/tool/requestUserInput" => Some(json!({"answers": {}})),
        _ => None,
    }
}

/// Keep this lease for the live turn. Dropping it invalidates every pending answer.
pub(in crate::ai) struct TurnConfirmations {
    handler: ApprovalHandler,
    worker: Option<JoinHandle<()>>,
}

impl TurnConfirmations {
    pub(in crate::ai::tools::task_tools) fn close(&self) {
        self.handler.close();
    }

    /// Release the answer channel or terminal before returning to the caller.
    pub(in crate::ai) async fn finish(mut self) {
        self.close();
        if let Some(worker) = self.worker.take() {
            let _ = worker.await;
        }
    }
}

impl Drop for TurnConfirmations {
    fn drop(&mut self) {
        self.close();
    }
}

impl AppServer {
    /// Attach before calling `start_turn`. Initialization and history requests
    /// continue declining approvals, including while an unattached turn runs.
    pub(in crate::ai) fn forward_confirmations(
        &self,
        thread_id: &str,
        source: &str,
        channel: ConfirmationChannel,
        cancel: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<TurnConfirmations, AppServerError> {
        let (handler, mut queue) = self.rpc.handle_approvals(thread_id)?;
        let responses = handler.clone();
        let backend = self.backend.resolve().descriptor().text.display_name;
        let source = format!("{backend} {source}");
        let worker = tokio::task::spawn_blocking(move || {
            while let Some(approval) = queue.blocking_recv() {
                let parent_interrupted = channel.interruption();
                let cancelled = || {
                    approval.cancelled.load(Ordering::Acquire)
                        || cancel.load(Ordering::Acquire)
                        || shutdown.load(Ordering::Acquire)
                        || parent_interrupted()
                };
                let decision = if cancelled() {
                    Decision::Cancel
                } else {
                    let PendingApproval {
                        request,
                        kind,
                        file_changes,
                        ..
                    } = &approval;
                    let prompt = kind.prompt(&request.params, file_changes.as_deref(), &source);
                    if channel.fits_prompt(&prompt) {
                        channel
                            .ask(
                                &prompt,
                                &format!("{prompt}Allow? (y/n, Esc to cancel) "),
                                cancelled,
                            )
                            .into()
                    } else {
                        Decision::Decline
                    }
                };
                responses.respond(&approval, || {
                    let decision = if cancelled() {
                        Decision::Cancel
                    } else {
                        decision
                    };
                    approval.kind.response(&approval.request.params, decision)
                });
            }
        });
        Ok(TurnConfirmations {
            handler,
            worker: Some(worker),
        })
    }
}
