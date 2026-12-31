use aios_kernel::primitives::LlmReportedTokens;
use serde_json::Value;

use crate::ai::history::ProxyMessagePhase;

use super::super::exec::events::{item_activity_for_type, truncate_head};
use super::{
    AppServerError, AppServerTurn, AppServerTurnId, AppServerTurnStatus,
    profile::AppServerProtocol,
    required_string,
    rpc::{Notification, Response, RpcNotifications},
};

#[derive(Debug)]
pub(crate) struct AppServerEvent {
    pub(crate) turn: AppServerTurnId,
    pub(crate) kind: AppServerEventKind,
}

#[derive(Debug)]
pub(crate) enum AppServerEventKind {
    TurnStarted,
    TurnCompleted {
        status: AppServerTurnStatus,
        error: Option<String>,
    },
    MessageDelta {
        item_id: String,
        delta: String,
    },
    MessageStarted {
        item_id: String,
        phase: ProxyMessagePhase,
    },
    MessageCompleted {
        item_id: String,
        text: String,
        phase: Option<ProxyMessagePhase>,
    },
    UserMessageStarted {
        item_id: String,
        client_id: Option<String>,
    },
    Activity {
        item_id: String,
        text: String,
        failed: bool,
        started: bool,
        phase: &'static str,
    },
    ItemFinished {
        item_id: String,
    },
    ItemStarted {
        item_id: String,
        phase: &'static str,
    },
    Compaction(AppServerCompaction),
    Usage(AppServerUsage),
    Error {
        message: String,
        will_retry: bool,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AppServerCompaction {
    Waiting,
    Ready,
    Started,
    Completed,
}

#[derive(Debug)]
pub(crate) struct AppServerUsage {
    pub(crate) total: LlmReportedTokens,
    pub(crate) last: LlmReportedTokens,
    pub(crate) model: Option<String>,
}

impl AppServerUsage {
    /// A reset or missing counter leaves its delta unknown.
    pub(crate) fn delta_since(&self, previous: LlmReportedTokens) -> LlmReportedTokens {
        fn delta(current: Option<u64>, previous: Option<u64>) -> Option<u64> {
            current?.checked_sub(previous?)
        }
        LlmReportedTokens {
            prompt_tokens: delta(self.total.prompt_tokens, previous.prompt_tokens),
            completion_tokens: delta(self.total.completion_tokens, previous.completion_tokens),
            cached_prompt_tokens: delta(
                self.total.cached_prompt_tokens,
                previous.cached_prompt_tokens,
            ),
            reasoning_tokens: delta(self.total.reasoning_tokens, previous.reasoning_tokens),
        }
    }
}

pub(crate) struct AppServerEvents {
    notifications: RpcNotifications,
    protocol: AppServerProtocol,
    track_items: bool,
}

pub(crate) struct AppServerSteerResponse {
    pub(super) id: u64,
    pub(super) result: Response,
}

pub(crate) enum AppServerMessage {
    Event(AppServerEvent),
    SteerResponse(AppServerSteerResponse),
}

impl AppServerEvents {
    pub(super) fn new(notifications: RpcNotifications, protocol: AppServerProtocol) -> Self {
        Self {
            notifications,
            protocol,
            track_items: false,
        }
    }

    pub(in crate::ai::tools::task_tools) fn track_items(&mut self) {
        self.track_items = true;
    }

    /// Events are independent of RPC responses. Compare the whole turn ID when routing them.
    pub(crate) async fn next(&mut self) -> Result<AppServerEvent, AppServerError> {
        loop {
            if let AppServerMessage::Event(event) = self.next_message().await? {
                return Ok(event);
            }
        }
    }

    pub(crate) async fn next_message(&mut self) -> Result<AppServerMessage, AppServerError> {
        loop {
            match self.notifications.next().await? {
                Notification::Event { method, params } => {
                    if let Some(event) = self.decode(&method, params)? {
                        return Ok(AppServerMessage::Event(event));
                    }
                }
                Notification::SteerResponse { id, response } => {
                    return Ok(AppServerMessage::SteerResponse(AppServerSteerResponse {
                        id,
                        result: response,
                    }));
                }
            }
        }
    }

    fn decode(
        &self,
        method: &str,
        params: Value,
    ) -> Result<Option<AppServerEvent>, AppServerError> {
        use AppServerEventKind::*;
        if matches!(method, "turn/started" | "turn/completed") {
            let turn =
                AppServerTurn::decode(required_string(&params, "threadId")?, &params["turn"])?;
            let in_progress = turn.status == AppServerTurnStatus::InProgress;
            let kind = match (method, in_progress) {
                ("turn/started", true) => TurnStarted,
                ("turn/completed", false) => TurnCompleted {
                    status: turn.status,
                    error: turn.error,
                },
                _ => {
                    return Err(AppServerError::Protocol(format!(
                        "{method} has an invalid turn status"
                    )));
                }
            };
            return Ok(Some(AppServerEvent {
                turn: turn.id,
                kind,
            }));
        }
        let kind = match method {
            "item/agentMessage/delta" => MessageDelta {
                item_id: required_string(&params, "itemId")?.to_owned(),
                delta: params["delta"]
                    .as_str()
                    .ok_or_else(|| AppServerError::Protocol("missing agent message delta".into()))?
                    .to_owned(),
            },
            "item/started" | "item/completed" => {
                let item = &params["item"];
                let started = method == "item/started";
                match item_event(item, started, self.protocol, self.track_items)? {
                    Some(event) => event,
                    None if self.track_items => match item_lifecycle(item, started)? {
                        Some(event) => event,
                        None => return Ok(None),
                    },
                    None => return Ok(None),
                }
            }
            "thread/compacted" => Compaction(AppServerCompaction::Completed),
            "queue/status"
                if self.protocol == AppServerProtocol::TraeCli
                    && params["operation"] == "contextCompaction" =>
            {
                Compaction(match params["state"].as_str() {
                    Some("queued" | "waiting") => AppServerCompaction::Waiting,
                    Some("ready") => AppServerCompaction::Ready,
                    _ => return Ok(None),
                })
            }
            "thread/tokenUsage/updated" => Usage(AppServerUsage {
                total: usage_tokens(&params["tokenUsage"]["total"]),
                last: usage_tokens(&params["tokenUsage"]["last"]),
                model: params["context"]["model"].as_str().map(str::to_owned),
            }),
            "error" => Error {
                message: required_string(&params["error"], "message")?.to_owned(),
                will_retry: params["willRetry"].as_bool().unwrap_or(false),
            },
            _ => return Ok(None),
        };
        Ok(Some(AppServerEvent {
            turn: AppServerTurnId {
                thread_id: required_string(&params, "threadId")?.to_owned(),
                turn_id: required_string(&params, "turnId")?.to_owned(),
            },
            kind,
        }))
    }
}

fn item_event(
    item: &Value,
    started: bool,
    protocol: AppServerProtocol,
    track_items: bool,
) -> Result<Option<AppServerEventKind>, AppServerError> {
    use AppServerEventKind::*;
    let id = || required_string(item, "id").map(str::to_owned);
    let kind = match item["type"].as_str() {
        Some("agentMessage") if started => {
            let Some(phase) = message_phase(item) else {
                return Ok(None);
            };
            MessageStarted {
                item_id: id()?,
                phase,
            }
        }
        Some("agentMessage") => MessageCompleted {
            item_id: id()?,
            text: item["text"]
                .as_str()
                .ok_or_else(|| AppServerError::Protocol("missing completed agent text".into()))?
                .to_owned(),
            phase: message_phase(item),
        },
        Some("userMessage")
            if started
                || (protocol == AppServerProtocol::Codex && item["clientId"].is_string()) =>
        {
            UserMessageStarted {
                item_id: id()?,
                client_id: (protocol == AppServerProtocol::Codex)
                    .then(|| item["clientId"].as_str().map(str::to_owned))
                    .flatten(),
            }
        }
        Some("contextCompaction") => Compaction(if started {
            AppServerCompaction::Started
        } else {
            AppServerCompaction::Completed
        }),
        Some("webSearch") => {
            let detail = web_search_detail(item);
            if started && detail.is_none() {
                return Ok(None);
            }
            Activity {
                item_id: id()?,
                text: detail.map_or_else(
                    || "web search".to_owned(),
                    |text| format!("web search: {}", truncate_head(text, 80)),
                ),
                failed: false,
                started,
                phase: "running tool",
            }
        }
        Some("dynamicToolCall") => {
            let tool = item["tool"].as_str().unwrap_or("dynamic");
            let name = item["namespace"]
                .as_str()
                .filter(|name| !name.is_empty())
                .map_or_else(
                    || tool.to_owned(),
                    |namespace| format!("{namespace}.{tool}"),
                );
            Activity {
                item_id: id()?,
                text: format!("tool {}", truncate_head(&name, 80)),
                failed: !started && (item["status"] == "failed" || item["success"] == false),
                started,
                phase: "running tool",
            }
        }
        Some(kind @ ("commandExecution" | "fileChange" | "mcpToolCall")) => {
            let failed = !started
                && (matches!(item["status"].as_str(), Some("failed" | "declined"))
                    || item["exitCode"].as_i64().is_some_and(|code| code != 0));
            if track_items && !started && !failed {
                return Ok(None);
            }
            let text = match kind {
                "commandExecution" => item_activity_for_type(item, "command_execution"),
                "mcpToolCall" => item_activity_for_type(item, "mcp_tool_call"),
                _ => item["changes"][0]["path"]
                    .as_str()
                    .map(|path| format!("file change: {}", truncate_head(path, 80)))
                    .unwrap_or_else(|| "file change".to_owned()),
            };
            Activity {
                item_id: id()?,
                text,
                failed,
                started,
                phase: if kind == "commandExecution" {
                    "running command"
                } else {
                    "running tool"
                },
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(kind))
}

fn item_lifecycle(
    item: &Value,
    started: bool,
) -> Result<Option<AppServerEventKind>, AppServerError> {
    use AppServerEventKind::*;
    let id = || required_string(item, "id").map(str::to_owned);
    Ok(Some(match (item["type"].as_str(), started) {
        (Some("reasoning"), true) => ItemStarted {
            item_id: id()?,
            phase: "thinking",
        },
        (Some("agentMessage"), true) => ItemStarted {
            item_id: id()?,
            phase: "writing response",
        },
        (Some("reasoning" | "commandExecution" | "fileChange" | "mcpToolCall"), false) => {
            ItemFinished { item_id: id()? }
        }
        _ => return Ok(None),
    }))
}

fn message_phase(item: &Value) -> Option<ProxyMessagePhase> {
    match item["phase"].as_str()? {
        "commentary" => Some(ProxyMessagePhase::Commentary),
        "partial_answer" => Some(ProxyMessagePhase::PartialAnswer),
        "final_answer" => Some(ProxyMessagePhase::FinalAnswer),
        _ => None,
    }
}

fn web_search_detail(item: &Value) -> Option<&str> {
    let action = &item["action"];
    [
        &item["query"],
        &action["query"],
        &action["queries"][0],
        &action["url"],
        &action["pattern"],
    ]
    .into_iter()
    .filter_map(Value::as_str)
    .find(|text| !text.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn proxy_decodes_optional_message_phases_for_both_protocols() {
        for protocol in [AppServerProtocol::Codex, AppServerProtocol::TraeCli] {
            for (value, phase) in [
                (json!("commentary"), Some(ProxyMessagePhase::Commentary)),
                (
                    json!("partial_answer"),
                    Some(ProxyMessagePhase::PartialAnswer),
                ),
                (json!("final_answer"), Some(ProxyMessagePhase::FinalAnswer)),
                (json!("unknown"), None),
                (Value::Null, None),
            ] {
                let item =
                    json!({"type": "agentMessage", "id": "reply", "text": "Hello", "phase": value});
                assert!(matches!(
                    item_event(&item, false, protocol, false).unwrap(),
                    Some(AppServerEventKind::MessageCompleted { phase: actual, .. }) if actual == phase
                ));
                let started = item_event(&item, true, protocol, false).unwrap();
                if let Some(phase) = phase {
                    assert!(matches!(
                        started,
                        Some(AppServerEventKind::MessageStarted { phase: actual, .. }) if actual == phase
                    ));
                } else {
                    assert!(started.is_none());
                }
            }
        }
    }

    #[test]
    fn proxy_previews_search_action_and_dynamic_tool_failures() {
        let protocol = AppServerProtocol::Codex;
        let mut search = json!({"type": "webSearch", "id": "search", "query": ""});
        assert!(
            item_event(&search, true, protocol, false)
                .unwrap()
                .is_none()
        );
        search["action"] = json!({"type": "search", "queries": ["fixture query"]});
        assert!(matches!(
            item_event(&search, false, protocol, false).unwrap(),
            Some(AppServerEventKind::Activity { text, failed: false, .. })
                if text == "web search: fixture query"
        ));
        for (status, success, failed) in [
            ("completed", Some(true), false),
            ("completed", Some(false), true),
            ("failed", None, true),
        ] {
            let tool = json!({
                "type": "dynamicToolCall", "id": "tool", "namespace": "fixture", "tool": "lookup",
                "status": status, "success": success, "arguments": {"secret": "not displayed"},
            });
            assert!(matches!(
                item_event(&tool, false, protocol, false).unwrap(),
                Some(AppServerEventKind::Activity { text, failed: actual, .. })
                    if text == "tool fixture.lookup" && actual == failed
            ));
        }
    }

    #[test]
    fn proxy_command_execution_preserves_full_command_for_both_protocols() {
        let command = format!(
            "/usr/bin/zsh -lc 'printf \"%s\\n\" \"quoted 'single' 中文 🧭\" && cargo test --bin a -- --nocapture'\n# trailing 🚀 {}",
            "长参数🙂".repeat(40),
        );
        assert!(command.chars().count() > 80);
        for protocol in [AppServerProtocol::Codex, AppServerProtocol::TraeCli] {
            let started = json!({
                "type": "commandExecution", "id": "cmd", "command": command,
            });
            assert!(matches!(
                item_event(&started, true, protocol, false).unwrap(),
                Some(AppServerEventKind::Activity { text, failed: false, .. })
                    if text == format!("command: {command}")
            ));
            let failed = json!({
                "type": "commandExecution", "id": "cmd", "command": command,
                "status": "failed", "exitCode": 2,
            });
            assert!(matches!(
                item_event(&failed, false, protocol, false).unwrap(),
                Some(AppServerEventKind::Activity { text, failed: true, .. })
                    if text == format!("command: {command}")
            ));
            let completed = json!({
                "type": "commandExecution", "id": "cmd", "command": command,
                "status": "completed", "exitCode": 0,
            });
            assert!(matches!(
                item_event(&completed, false, protocol, false).unwrap(),
                Some(AppServerEventKind::Activity { text, failed: false, started: false, .. })
                    if text == format!("command: {command}")
            ));
            assert!(
                item_event(&completed, false, protocol, true)
                    .unwrap()
                    .is_none()
            );
        }
    }
}

pub(super) fn usage_tokens(value: &Value) -> LlmReportedTokens {
    LlmReportedTokens {
        prompt_tokens: value["inputTokens"].as_u64(),
        completion_tokens: value["outputTokens"].as_u64(),
        cached_prompt_tokens: value["cachedInputTokens"].as_u64(),
        reasoning_tokens: value["reasoningOutputTokens"].as_u64(),
    }
}

pub(super) fn zero_usage() -> LlmReportedTokens {
    LlmReportedTokens {
        prompt_tokens: Some(0),
        completion_tokens: Some(0),
        cached_prompt_tokens: Some(0),
        reasoning_tokens: Some(0),
    }
}
