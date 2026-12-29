//! Display-only comparison of final citations with reader-owned snapshots.
//!
//! A byte difference is not a verdict on the answer. Unknown provenance, partial
//! coverage, permissions, concurrent reads, and resource limits produce no notice.

use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use crate::ai::history::Message;
use crate::ai::path_utils::normalize_lexical;
use crate::ai::tools::storage::file_store::FileStore;
use crate::ai::tools::storage::read_evidence::{ReadSnapshot, text_digest};
use crate::ai::types::App;
use rust_tools::commonw::FastMap;

use super::final_citations::{FinalCitation, final_response_citations};

const MAX_CITATIONS: usize = 8;
const MAX_FILE_BYTES: usize = 256 * 1024;
const MAX_TOTAL_BYTES: usize = 2 * 1024 * 1024;
const CHECK_BUDGET: Duration = Duration::from_millis(50);

fn citation_path(raw: &str, cwd: &Path) -> Option<PathBuf> {
    if raw.is_empty() || raw.starts_with('~') || raw.contains(':') {
        return None;
    }
    let path = Path::new(raw);
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return None;
    }
    Some(normalize_lexical(&if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }))
}

/// Resolve a recorded read_file call the same way the reader resolved it, then
/// collapse an existing symlink to the canonical path recorded by the store.
fn observed_read_path(raw: &str) -> Option<PathBuf> {
    if raw.is_empty() || raw.starts_with("session-asset:") {
        return None;
    }
    let resolved = FileStore::new(PathBuf::from(raw)).path().to_path_buf();
    Some(std::fs::canonicalize(&resolved).unwrap_or(resolved))
}

/// Require an exact result from the latest matching call in canonical history.
/// Parsing or projecting a historical result never creates new read evidence.
fn latest_read_matches(snapshot: &ReadSnapshot, messages: &[Message]) -> bool {
    for message in messages
        .iter()
        .rev()
        .filter(|message| message.role == "assistant")
    {
        let Some(calls) = message.tool_calls.as_ref() else {
            continue;
        };
        let matching = calls
            .iter()
            .filter_map(|call| {
                if call.function.name != "read_file" {
                    return None;
                }
                let mut args =
                    serde_json::from_str::<serde_json::Value>(&call.function.arguments).ok()?;
                crate::ai::driver::tools::canonicalize_builtin_args("read_file", &mut args);
                let read =
                    crate::ai::tools::service::file::parse_read_file_window_args(&args).ok()?;
                (observed_read_path(read.file_path)? == snapshot.path).then_some((call, args))
            })
            .collect::<Vec<_>>();
        if matching.is_empty() {
            continue;
        }
        // Parallel calls to one target have no trustworthy latest-read ordering.
        if matching.len() != 1 {
            return false;
        }
        let (call, args) = &matching[0];
        if text_digest(&args.to_string()) != snapshot.arguments_digest {
            return false;
        }
        let results = messages
            .iter()
            .filter(|result| {
                result.role == "tool" && result.tool_call_id.as_deref() == Some(call.id.as_str())
            })
            .collect::<Vec<_>>();
        return results.len() == 1
            && results[0].content.as_str().is_some_and(|text| {
                super::super::super::progress::classify_tool_result_progress(text)
                    == super::super::super::progress::ToolResultProgressStatus::Success
                    && text_digest(text) == snapshot.result_digest
            });
    }
    false
}

fn snapshot_range<'a>(
    snapshot: &'a ReadSnapshot,
    citation: &FinalCitation,
) -> Option<&'a [[u8; 32]]> {
    let start = usize::try_from(citation.start_line).ok()?;
    let end = usize::try_from(citation.end_line).ok()?;
    let offset = start.checked_sub(snapshot.start)?;
    let length = end.checked_sub(start)?.checked_add(1)?;
    snapshot.lines.get(offset..offset.checked_add(length)?)
}

/// Two equal, complete bounded reads avoid reporting a torn/changing sample.
/// FileStore retains VFS access checks; arbitrary output never becomes a command.
fn current_content(path: &Path, remaining_bytes: &mut usize) -> Option<String> {
    if std::fs::canonicalize(path).ok().as_deref() != Some(path) {
        return None;
    }
    let store = FileStore::new(path.to_path_buf());
    store.validate_read_access().ok()?;
    let stat = store.stat().ok()?;
    if !stat.is_file || stat.size > MAX_FILE_BYTES as u64 {
        return None;
    }
    let charge = usize::try_from(stat.size)
        .ok()?
        .checked_add(1)?
        .checked_mul(2)?;
    *remaining_bytes = remaining_bytes.checked_sub(charge)?;
    let limit = usize::try_from(stat.size).ok()?.checked_add(1)?;
    let first = store.read_range(0, limit).ok()?;
    if !first.hit_eof {
        return None;
    }
    let second = store.read_range(0, limit).ok()?;
    if !second.hit_eof || first.content != second.content {
        return None;
    }
    let after = store.stat().ok()?;
    if !after.is_file || after.size != stat.size {
        return None;
    }
    Some(second.content)
}

fn notice_with_snapshots(
    final_text: &str,
    snapshots: &[ReadSnapshot],
    messages: &[Message],
    cwd: &Path,
) -> Option<String> {
    let started = Instant::now();
    let mut remaining_bytes = MAX_TOTAL_BYTES;
    let mut contents: FastMap<PathBuf, Option<String>> = FastMap::default();
    let mut changed = Vec::new();
    for citation in final_response_citations(final_text)
        .into_iter()
        .take(MAX_CITATIONS)
    {
        if started.elapsed() >= CHECK_BUDGET {
            break;
        }
        let Some(path) = citation_path(&citation.path, cwd) else {
            continue;
        };
        let Some(snapshot) = snapshots.iter().find(|snapshot| snapshot.path == path) else {
            continue;
        };
        let Some(old) = snapshot_range(snapshot, &citation) else {
            continue;
        };
        if !latest_read_matches(snapshot, messages) {
            continue;
        }
        if !contents.contains_key(&path) {
            let content = current_content(&path, &mut remaining_bytes);
            contents.insert(path.clone(), content);
        }
        let Some(content) = contents.get(&path).and_then(|content| content.as_deref()) else {
            continue;
        };
        if started.elapsed() >= CHECK_BUDGET {
            break;
        }
        let lines = content.lines().collect::<Vec<_>>();
        let Some(start) = usize::try_from(citation.start_line)
            .ok()
            .and_then(|line| line.checked_sub(1))
        else {
            continue;
        };
        let Some(end) = usize::try_from(citation.end_line).ok() else {
            continue;
        };
        let Some(current) = lines.get(start..end) else {
            continue;
        };
        if current
            .iter()
            .map(|line| text_digest(line))
            .ne(old.iter().copied())
        {
            let label = crate::ai::driver::print::sanitize_for_terminal(&citation.text);
            if !changed.contains(&label) {
                changed.push(label);
            }
        }
    }
    if changed.is_empty() {
        return None;
    }
    Some(format!(
        "[Runtime notice] At this check, the cited lines differed from the recorded read_file snapshot: {}. This does not establish that the answer is wrong. This notice neither changes the answer nor requests a model retry.",
        changed.join(", ")
    ))
}

pub(in crate::ai::driver::turn_runtime) fn citation_drift_notice(
    app: &App,
    final_text: &str,
    messages: &[Message],
) -> Option<String> {
    // Automatic reads must never bypass configured permissions or custom middleware.
    // Without a shared non-interactive authorization contract, skip every such setup.
    if !app.tool_middlewares.is_empty() {
        return None;
    }
    let context = crate::ai::driver::runtime_ctx::try_current()?;
    let snapshots = context.read_evidence.lock().ok()?.snapshots();
    if snapshots.is_empty() {
        return None;
    }
    let cwd = crate::ai::driver::runtime_ctx::effective_cwd().ok()?;
    notice_with_snapshots(final_text, &snapshots, messages, &cwd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::tools::storage::read_evidence::ReadEvidenceStore;
    use crate::ai::types::{FunctionCall, ToolCall};

    struct Fixture {
        dir: PathBuf,
        path: PathBuf,
    }
    impl Fixture {
        fn new(content: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("citation-drift-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&dir).unwrap();
            let dir = std::fs::canonicalize(dir).unwrap();
            let path = dir.join("source.rs");
            std::fs::write(&path, content).unwrap();
            Self { dir, path }
        }
        fn observe(
            &self,
            content: &str,
            complete: usize,
            result: &str,
        ) -> (Vec<ReadSnapshot>, Vec<Message>) {
            let args = serde_json::json!({"file_path": self.path.to_str().unwrap()});
            let mut evidence = ReadEvidenceStore::default();
            evidence.record(&self.path, &args, content, 0, complete, result);
            let call = ToolCall {
                id: "read-1".into(),
                tool_type: "function".into(),
                function: FunctionCall {
                    name: "read_file".into(),
                    arguments: args.to_string(),
                },
            };
            let mut assistant = Message::text("assistant", "");
            assistant.tool_calls = Some(vec![call]);
            let mut result_message = Message::text("tool", result);
            result_message.tool_call_id = Some("read-1".into());
            let messages = vec![assistant, result_message];
            (evidence.snapshots(), messages)
        }
        fn notice(
            &self,
            snapshots: &[ReadSnapshot],
            messages: &[Message],
            line: usize,
        ) -> Option<String> {
            notice_with_snapshots(
                &format!("See source.rs:{line}."),
                snapshots,
                messages,
                &self.dir,
            )
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn citation_drift_reports_difference_without_mutating_messages_or_answer() {
        let fixture = Fixture::new("old\nunchanged\n");
        let (snapshots, messages) =
            fixture.observe("old\nunchanged\n", 2, "     1\told\n     2\tunchanged");
        assert!(fixture.notice(&snapshots, &messages, 1).is_none());
        std::fs::write(&fixture.path, "new\nunchanged\n").unwrap();
        let before = serde_json::to_string(&messages).unwrap();
        let notice = fixture.notice(&snapshots, &messages, 1).unwrap();
        assert!(notice.contains("does not establish that the answer is wrong"));
        assert_eq!(serde_json::to_string(&messages).unwrap(), before);
        assert!(fixture.notice(&snapshots, &messages, 2).is_none());
    }

    #[test]
    fn citation_drift_matches_canonicalized_read_file_aliases() {
        let fixture = Fixture::new("old\n");
        let mut evidence = ReadEvidenceStore::default();
        evidence.record(
            &fixture.path,
            &serde_json::json!({"file_path": fixture.path.to_str().unwrap()}),
            "old\n",
            0,
            1,
            "old",
        );
        let snapshots = evidence.snapshots();
        std::fs::write(&fixture.path, "new\n").unwrap();
        for arguments in [
            serde_json::json!({"path": fixture.path.to_str().unwrap()}),
            serde_json::json!({
                "path": "/ignored",
                "file_path": fixture.path.to_str().unwrap()
            }),
        ] {
            let call = ToolCall {
                id: "read-1".into(),
                tool_type: "function".into(),
                function: FunctionCall {
                    name: "read_file".into(),
                    arguments: arguments.to_string(),
                },
            };
            let mut assistant = Message::text("assistant", "");
            assistant.tool_calls = Some(vec![call]);
            let mut result = Message::text("tool", "old");
            result.tool_call_id = Some("read-1".into());
            assert!(
                fixture
                    .notice(&snapshots, &[assistant, result], 1)
                    .is_some()
            );
        }
    }

    #[test]
    fn citation_drift_read_service_records_snapshot_used_by_notice() {
        use crate::ai::driver::runtime_ctx;
        use std::sync::{Arc, Mutex};

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let fixture = Fixture::new("first\nsecond\n");
        let app = crate::ai::middleware::test_util::test_app();
        let context = runtime_ctx::DriverContext::new(
            app.clone(),
            Arc::new(Mutex::new(crate::ai::mcp::McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        let args = serde_json::json!({"file_path": "source.rs", "offset": 1, "limit": 2});
        let rendered = runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.dir.clone(), || {
            runtime_ctx::DRIVER_CTX.sync_scope(context.clone(), || {
                crate::ai::tools::service::file::execute_read_file(&args).unwrap()
            })
        });
        let call = ToolCall {
            id: "read-1".into(),
            tool_type: "function".into(),
            function: FunctionCall {
                name: "read_file".into(),
                arguments: args.to_string(),
            },
        };
        let mut assistant = Message::text("assistant", "");
        assistant.tool_calls = Some(vec![call]);
        let mut result = Message::text("tool", rendered);
        result.tool_call_id = Some("read-1".into());
        let messages = vec![assistant, result];
        std::fs::write(&fixture.path, "changed\nsecond\n").unwrap();
        let notice = runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.dir.clone(), || {
            runtime_ctx::DRIVER_CTX.sync_scope(context, || {
                citation_drift_notice(&app, "See `source.rs:1`.", &messages)
            })
        });
        assert!(notice.is_some());
    }

    #[test]
    fn citation_drift_unknown_partial_or_projected_evidence_is_silent() {
        let fixture = Fixture::new("old\nsecond\n");
        let (snapshots, mut messages) = fixture.observe("old\nsecond\n", 1, "old\nse…");
        std::fs::write(&fixture.path, "new\nchanged\n").unwrap();
        assert!(fixture.notice(&snapshots, &messages, 2).is_none());
        messages[1].content = serde_json::Value::String("archived result pointer".into());
        assert!(fixture.notice(&snapshots, &messages, 1).is_none());
        assert!(fixture.notice(&snapshots, &[], 1).is_none());
        assert!(fixture.notice(&[], &messages, 1).is_none());
    }

    #[test]
    fn citation_drift_latest_read_and_parallel_ambiguity_are_conservative() {
        let fixture = Fixture::new("old\n");
        let (snapshots, mut messages) = fixture.observe("old\n", 1, "old");
        std::fs::write(&fixture.path, "new\n").unwrap();
        let mut later = messages[0].clone();
        later.tool_calls.as_mut().unwrap()[0].id = "read-2".into();
        messages.push(later.clone());
        let mut result = Message::text("tool", "new");
        result.tool_call_id = Some("read-2".into());
        messages.push(result);
        assert!(fixture.notice(&snapshots, &messages, 1).is_none());
        messages.truncate(2);
        messages[0]
            .tool_calls
            .as_mut()
            .unwrap()
            .push(later.tool_calls.unwrap().remove(0));
        assert!(fixture.notice(&snapshots, &messages, 1).is_none());
    }

    #[test]
    fn citation_drift_examples_ambiguous_paths_missing_and_large_files_are_silent() {
        let fixture = Fixture::new("old\n");
        let (snapshots, messages) = fixture.observe("old\n", 1, "old");
        std::fs::write(&fixture.path, "new\n").unwrap();
        assert!(
            notice_with_snapshots("```\nsource.rs:1\n```", &snapshots, &messages, &fixture.dir)
                .is_none()
        );
        assert!(citation_path("../source.rs", &fixture.dir).is_none());
        assert!(citation_path("session-asset:source.rs", &fixture.dir).is_none());
        std::fs::write(&fixture.path, "x".repeat(MAX_FILE_BYTES + 1)).unwrap();
        assert!(fixture.notice(&snapshots, &messages, 1).is_none());
        std::fs::remove_file(&fixture.path).unwrap();
        assert!(fixture.notice(&snapshots, &messages, 1).is_none());
    }
}
