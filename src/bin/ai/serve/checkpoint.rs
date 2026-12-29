//! Remote checkpoint routes used by `serve-chat`.

use super::*;
use crate::ai::driver::commands::{
    SERVE_CHECKPOINT_CONFIRM_ENV, SERVE_CHECKPOINT_CONFIRM_MARKER, SERVE_CHECKPOINT_CONFIRM_PROBE,
    SERVE_CHECKPOINT_CONFIRM_YES,
};
use crate::ai::history::{CheckpointHead, CheckpointStore, message_count_sqlite_read_only};

#[derive(Debug, Deserialize)]
pub(crate) struct CheckpointCommandReq {
    pub(crate) command: String,
    #[serde(default)]
    pub(crate) confirmed: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct CheckpointItem {
    pub(crate) name: String,
    pub(crate) message: Option<String>,
    pub(crate) modified_at: Option<String>,
    pub(crate) size_bytes: u64,
    pub(crate) storage_bytes: u64,
    pub(crate) parent: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct BranchItem {
    pub(crate) name: String,
    pub(crate) target: Option<String>,
    pub(crate) is_dangling: bool,
    pub(crate) is_current: bool,
    pub(crate) can_delete: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct HeadInfo {
    pub(crate) branch: Option<String>,
    pub(crate) target: Option<String>,
    pub(crate) detached: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct CheckpointState {
    pub(crate) checkpoints: Vec<String>,
    pub(crate) branches: Vec<String>,
    pub(crate) checkpoint_status: Option<String>,
    /// Structured counterparts are omitted on the degraded fallback path so the
    /// page falls back to the legacy string lists instead of treating empty
    /// arrays as authoritative.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) checkpoint_items: Option<Vec<CheckpointItem>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) branch_items: Option<Vec<BranchItem>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) head: Option<HeadInfo>,
    pub(crate) live_dirty: Option<bool>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CheckpointListResp {
    #[serde(flatten)]
    pub(crate) state: CheckpointState,
}

#[derive(Debug, Serialize)]
pub(crate) struct CheckpointCommandResp {
    pub(crate) output: String,
    pub(crate) confirmation: Option<String>,
    #[serde(flatten)]
    pub(crate) state: CheckpointState,
}

fn checkpoint_names(state: &ServeState, id: &str) -> Result<Vec<String>, String> {
    CheckpointStore::new(state.history_file.as_path(), id)
        .list()
        .map(|items| items.into_iter().map(|item| item.name).collect())
        .map_err(|err| err.to_string())
}

fn branch_names(state: &ServeState, id: &str) -> Result<Vec<String>, String> {
    CheckpointStore::new(state.history_file.as_path(), id)
        .list_branches()
        .map(|items| items.into_iter().map(|item| item.name).collect())
        .map_err(|err| err.to_string())
}

fn current_checkpoint_status(state: &ServeState, id: &str) -> Result<Option<String>, String> {
    CheckpointStore::new(state.history_file.as_path(), id)
        .current_status_label()
        .map_err(|err| err.to_string())
}

/// Whether the live session has messages that differ from the checked-out
/// checkpoint, mirroring the checkout command's clean check.
fn live_dirty(state: &ServeState, id: &str) -> Option<bool> {
    let session = SessionStore::new(state.history_file.as_path());
    let store = CheckpointStore::new(state.history_file.as_path(), id);
    // A message-count mismatch against the checked-out base already proves
    // dirty without loading the whole transcript on every panel refresh.
    if let Ok(Some(base_count)) = store.base_message_count()
        && let Ok(live_count) =
            message_count_sqlite_read_only(&session.session_history_file(id))
        && live_count != base_count
    {
        return Some(true);
    }
    let messages = session.read_all_messages(id).ok()?;
    if messages.is_empty() {
        return Some(false);
    }
    let clean = store.live_matches_base(&messages).ok()?;
    Some(!clean)
}

fn checkpoint_state(state: &ServeState, id: &str) -> Result<CheckpointState, String> {
    let store = CheckpointStore::new(state.history_file.as_path(), id);
    let checkpoints = store.list().map_err(|err| err.to_string())?;
    let head = match store.head_state() {
        Ok(CheckpointHead::Attached { branch, target }) => HeadInfo {
            branch: Some(branch),
            target,
            detached: false,
        },
        Ok(CheckpointHead::Detached(target)) => HeadInfo {
            branch: None,
            target,
            detached: true,
        },
        Err(_) => HeadInfo {
            branch: None,
            target: None,
            detached: true,
        },
    };
    let checkpoint_items = checkpoints
        .iter()
        .map(|item| CheckpointItem {
            name: item.name.clone(),
            message: item.message.clone(),
            modified_at: item.modified_local.map(|time| time.to_rfc3339()),
            size_bytes: item.size_bytes,
            storage_bytes: item.storage_bytes,
            parent: item.parent.clone(),
        })
        .collect();
    let checkpoint_names = checkpoints.into_iter().map(|item| item.name).collect();
    let branches = store.list_branches().unwrap_or_default();
    let branch_items = branches
        .iter()
        .map(|branch| BranchItem {
            name: branch.name.clone(),
            target: branch.target.clone(),
            is_dangling: branch.is_dangling,
            is_current: !head.detached && head.branch.as_deref() == Some(branch.name.as_str()),
            can_delete: store.branch_deletable(&branch.name).unwrap_or(false),
        })
        .collect();
    let branch_names = branches.into_iter().map(|branch| branch.name).collect();
    Ok(CheckpointState {
        checkpoints: checkpoint_names,
        branches: branch_names,
        checkpoint_status: store.current_status_label().unwrap_or_default(),
        checkpoint_items: Some(checkpoint_items),
        branch_items: Some(branch_items),
        head: Some(head),
        live_dirty: live_dirty(state, id),
    })
}

fn validate_checkpoint_command(command: &str) -> Result<(), String> {
    let first = command.split_whitespace().next().unwrap_or_default();
    if matches!(first, "/git" | ":git") {
        Ok(())
    } else {
        Err("expected a /git command".to_string())
    }
}

fn run_checkpoint_child(
    id: &str,
    command: &str,
    confirmed: bool,
    cwd: &std::path::Path,
) -> std::io::Result<std::process::Output> {
    let mut child = std::process::Command::new(runtime_exe()?);
    child
        .arg("--session")
        .arg(id)
        // `--` keeps the client's `/git` line out of option parsing, so a
        // quoted message and any `-flag` inside it arrive verbatim.
        .arg("--")
        .arg(command)
        // The checkpoint runs in the session's virtual cwd, exactly like
        // every turn child, so cwd-relative reads resolve per session
        // rather than against the daemon's directory.
        .current_dir(cwd)
        .env(background::SERVE_CHILD_ENV, "1")
        .env(
            SERVE_CHECKPOINT_CONFIRM_ENV,
            if confirmed {
                SERVE_CHECKPOINT_CONFIRM_YES
            } else {
                SERVE_CHECKPOINT_CONFIRM_PROBE
            },
        )
        .output()
}

fn split_checkpoint_confirmation(stdout: &str) -> (String, Option<String>) {
    let mut output = Vec::new();
    let mut confirmation = None;
    for line in stdout.lines() {
        if let Some(prompt) = line.strip_prefix(SERVE_CHECKPOINT_CONFIRM_MARKER) {
            confirmation = Some(prompt.to_string());
        } else if confirmation.is_none()
            || !matches!(
                line,
                "Canceled: nothing was changed." | "Checkpoint clear canceled by user."
            )
        {
            output.push(line);
        }
    }
    let output = if output.is_empty() {
        String::new()
    } else {
        format!("{}\n", output.join("\n"))
    };
    (output, confirmation)
}

pub(crate) async fn list_checkpoints(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> impl IntoResponse {
    if let Err(err) = check_auth(&state, &headers) {
        return err.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    if !SessionStore::new(state.history_file.as_path())
        .session_history_file(&id)
        .exists()
    {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "session not found"})),
        )
            .into_response();
    }
    match checkpoint_state(&state, &id) {
        Ok(state_payload) => Json(CheckpointListResp {
            state: state_payload,
        })
        .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err})),
        )
            .into_response(),
    }
}

pub(crate) async fn post_checkpoint_command(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<CheckpointCommandReq>,
) -> impl IntoResponse {
    if let Err(err) = check_auth(&state, &headers) {
        return err.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    if let Err(err) = validate_checkpoint_command(&req.command) {
        return bad_request(err).into_response();
    }

    let store = SessionStore::new(state.history_file.as_path());
    if !store.session_history_file(&id).exists() {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "session not found"})),
        )
            .into_response();
    }

    let lock = session_lock(&state, &id).await;
    let _guard = lock.lock().await;
    let session_cwd = session_cwd(&state, &id);
    let result = match run_checkpoint_child(&id, req.command.trim(), req.confirmed, &session_cwd)
    {
        Ok(result) => result,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "error": format!("failed to spawn checkpoint helper: {err}")
                })),
            )
                .into_response();
        }
    };
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    if !result.status.success() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(
                serde_json::json!({"error": format!("checkpoint command failed: {stderr}{stdout}")}),
            ),
        )
            .into_response();
    }
    let (mut output, confirmation) = split_checkpoint_confirmation(&stdout);
    if !stderr.is_empty() {
        output.push_str(&stderr);
    }
    let state_payload = checkpoint_state(&state, &id).unwrap_or_else(|_| CheckpointState {
        checkpoints: checkpoint_names(&state, &id).unwrap_or_default(),
        branches: branch_names(&state, &id).unwrap_or_default(),
        checkpoint_status: current_checkpoint_status(&state, &id).unwrap_or_default(),
        checkpoint_items: None,
        branch_items: None,
        head: None,
        live_dirty: None,
    });
    Json(CheckpointCommandResp {
        output,
        confirmation,
        state: state_payload,
    })
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirmation_marker_is_removed_from_remote_output() {
        let text = format!(
            "{SERVE_CHECKPOINT_CONFIRM_MARKER}Discard history? (y/n): \nCanceled: nothing was changed.\n"
        );
        let (output, confirmation) = split_checkpoint_confirmation(&text);
        assert!(output.is_empty());
        assert_eq!(confirmation.as_deref(), Some("Discard history? (y/n): "));
    }

    #[test]
    fn only_checkpoint_commands_are_accepted() {
        assert!(validate_checkpoint_command("/git tree").is_ok());
        assert!(validate_checkpoint_command("/git status").is_ok());
        assert!(validate_checkpoint_command(":git list").is_ok());
        assert!(validate_checkpoint_command("/cp tree").is_err());
        assert!(validate_checkpoint_command("/history").is_err());
    }

    #[test]
    fn checkpoint_state_keeps_legacy_fields_and_adds_structured_fields() {
        let resp = CheckpointListResp {
            state: CheckpointState {
                checkpoints: vec!["before".to_string()],
                branches: vec!["main".to_string()],
                checkpoint_status: Some("main@before".to_string()),
                checkpoint_items: Some(vec![CheckpointItem {
                    name: "before".to_string(),
                    message: Some("initial".to_string()),
                    modified_at: Some("2026-12-29T10:00:00+08:00".to_string()),
                    size_bytes: 2048,
                    storage_bytes: 1024,
                    parent: None,
                }]),
                branch_items: Some(vec![BranchItem {
                    name: "main".to_string(),
                    target: Some("before".to_string()),
                    is_dangling: false,
                    is_current: true,
                    can_delete: false,
                }]),
                head: Some(HeadInfo {
                    branch: Some("main".to_string()),
                    target: Some("before".to_string()),
                    detached: false,
                }),
                live_dirty: Some(true),
            },
        };
        let value = serde_json::to_value(&resp).unwrap();
        assert_eq!(value["checkpoints"], serde_json::json!(["before"]));
        assert_eq!(value["branches"], serde_json::json!(["main"]));
        assert_eq!(value["checkpoint_status"], "main@before");
        assert_eq!(value["checkpoint_items"][0]["name"], "before");
        assert_eq!(value["checkpoint_items"][0]["size_bytes"], 2048);
        assert_eq!(value["branch_items"][0]["can_delete"], false);
        assert_eq!(value["head"]["branch"], "main");
        assert_eq!(value["live_dirty"], true);
    }

    #[test]
    fn fallback_state_omits_structured_fields_so_legacy_lists_lead() {
        let resp = CheckpointListResp {
            state: CheckpointState {
                checkpoints: vec!["before".to_string()],
                branches: vec!["main".to_string()],
                checkpoint_status: Some("main@before".to_string()),
                checkpoint_items: None,
                branch_items: None,
                head: None,
                live_dirty: None,
            },
        };
        let value = serde_json::to_value(&resp).unwrap();
        assert_eq!(value["checkpoints"], serde_json::json!(["before"]));
        assert!(value.get("checkpoint_items").is_none());
        assert!(value.get("branch_items").is_none());
        assert!(value.get("head").is_none());
    }
}
