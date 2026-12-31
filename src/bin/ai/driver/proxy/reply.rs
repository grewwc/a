use std::io;

use rust_tools::commonw::{FastMap, FastSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ai::{
    background,
    history::{ProxyMessagePhase, ProxyPhaseSpan, ProxyReplyMetadata},
    tools::task_tools::{ProxyOutputMode, ProxyTranscript},
};

use super::{print_line, sanitize_for_terminal};

#[derive(Clone, Deserialize, Serialize)]
enum Piece {
    Text {
        item: usize,
        end: usize,
    },
    Activity {
        index: usize,
        item_id: Option<String>,
    },
}

#[derive(Clone, Default, Deserialize, Serialize)]
struct MessageDraft {
    streamed: String,
    completed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    phase: Option<ProxyMessagePhase>,
}

impl MessageDraft {
    /// A completed item can deliver its entire body in preceding deltas.
    fn body(&self, retain_drafts: bool) -> Option<&str> {
        match self.completed.as_deref() {
            Some(text) if !text.trim().is_empty() => Some(text),
            Some(_) => Some(&self.streamed),
            None => retain_drafts.then_some(self.streamed.as_str()),
        }
    }
}

pub(super) struct ReplyCheckpoint {
    pieces: usize,
    activities: usize,
    completed: Vec<bool>,
}

/// Record turn-wide retention and the continuation override for the saved input.
#[derive(Clone, Copy, Default, Deserialize, Serialize)]
pub(super) struct DraftRetention {
    #[serde(rename = "retain_drafts")]
    pub(super) for_turn: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) for_continued_input: bool,
}

impl DraftRetention {
    pub(super) fn for_original_input(self) -> bool {
        self.for_turn || self.for_continued_input
    }
}

#[derive(Deserialize, Serialize)]
struct PendingReply {
    input_id: i64,
    #[serde(flatten)]
    retention: DraftRetention,
    items: FastMap<String, usize>,
    messages: Vec<MessageDraft>,
    order: Vec<Piece>,
    activity: Vec<String>,
}

/// A Serve transcript segment ends at the next confirmed user input.
pub(super) struct Reply {
    pub(super) input_id: Option<i64>,
    pub(super) output: ProxyTranscript,
    terminal: bool,
    completed_phases: Vec<(usize, Option<ProxyMessagePhase>)>,
    items: FastMap<String, usize>,
    messages: Vec<MessageDraft>,
    order: Vec<Piece>,
    last_item: Option<usize>,
    streamed_activity: bool,
    phases: Vec<ProxyPhaseSpan>,
}

impl Reply {
    pub(super) fn new(input_id: Option<i64>) -> Self {
        let mode = match input_id {
            Some(id) if background::serve_live_streaming() => ProxyOutputMode::Streaming(id),
            _ => ProxyOutputMode::Quiet,
        };
        Self::with_output(input_id, mode)
    }

    pub(super) fn terminal() -> Self {
        Self::with_output(None, ProxyOutputMode::Terminal)
    }

    fn with_output(input_id: Option<i64>, mode: ProxyOutputMode) -> Self {
        Self {
            input_id,
            terminal: matches!(mode, ProxyOutputMode::Terminal),
            output: ProxyTranscript::new(mode),
            completed_phases: Vec::new(),
            items: FastMap::default(),
            messages: Vec::new(),
            order: Vec::new(),
            last_item: None,
            streamed_activity: false,
            phases: Vec::new(),
        }
    }

    fn item(&mut self, id: String) -> usize {
        *self.items.entry(id).or_insert_with(|| {
            let index = self.messages.len();
            self.messages.push(MessageDraft::default());
            index
        })
    }

    pub(super) fn delta(&mut self, id: String, text: &str) {
        let item = self.item(id);
        self.push(item, sanitize_for_terminal(text));
    }

    fn push(&mut self, item: usize, text: String) {
        if text.is_empty() {
            return;
        }
        let draft = &mut self.messages[item].streamed;
        draft.push_str(&text);
        self.order.push(Piece::Text {
            item,
            end: draft.len(),
        });
        if !self.terminal {
            self.publish_text(item, text);
        }
    }

    fn publish_text(&mut self, item: usize, text: String) {
        let separator = if self.last_item.is_none_or(|last| last == item) {
            ""
        } else {
            "\n\n"
        };
        self.last_item = Some(item);
        self.output.push_answer(separator, text);
    }

    pub(super) fn start_message(&mut self, id: String, phase: ProxyMessagePhase) {
        let item = self.item(id);
        self.messages[item].phase = Some(phase);
    }

    pub(super) fn has_turn_output(&self, retain_drafts: bool) -> bool {
        self.items.values().any(|&index| {
            self.messages[index]
                .body(retain_drafts)
                .is_some_and(|text| !text.trim().is_empty())
        }) || self.order.iter().any(|piece| {
            matches!(
                piece,
                Piece::Activity {
                    item_id: Some(_),
                    ..
                }
            )
        })
    }

    pub(super) fn last_completed_phase(&self) -> Option<ProxyMessagePhase> {
        self.completed_phases.last().and_then(|(_, phase)| *phase)
    }

    pub(super) fn begin_continuation(&mut self) {
        // Keep the last visible draft when the backend never completed its item.
        // A new turn can reuse item IDs, including in subsequent steer history.
        for (_, index) in self.items.drain() {
            let draft = &mut self.messages[index];
            if draft.completed.is_none() {
                draft.completed = Some(draft.streamed.clone());
            }
        }
        for piece in &mut self.order {
            if let Piece::Activity { item_id, .. } = piece {
                *item_id = None;
            }
        }
        self.completed_phases.clear();
    }

    pub(super) fn start_next_segment(&mut self, input_id: i64) {
        let mut next = Self::new(Some(input_id));
        // An item can finish after a steer even if its phase was declared before it.
        for (id, index) in std::mem::take(&mut self.items) {
            let draft = &self.messages[index];
            if draft.completed.is_none()
                && let Some(phase) = draft.phase
            {
                next.start_message(id, phase);
            }
        }
        *self = next;
    }

    pub(super) fn complete_message(
        &mut self,
        id: String,
        text: &str,
        phase: Option<ProxyMessagePhase>,
    ) {
        let text = sanitize_for_terminal(text);
        let item = self.item(id);
        if let Some(suffix) = text.strip_prefix(&self.messages[item].streamed) {
            self.push(item, suffix.to_owned());
        }
        self.messages[item].completed = Some(text);
        if self.terminal
            && let Some(body) = self.messages[item].body(false)
            && !body.trim().is_empty()
        {
            self.publish_text(item, body.to_owned());
        }
        self.completed_phases.push((item, phase));
        if let Some(phase) = phase {
            self.messages[item].phase = Some(phase);
        }
    }

    /// Terminal output is line-oriented. Print a delta-only item once the turn closes.
    pub(super) fn flush_terminal_drafts(&mut self) {
        if self.terminal {
            for item in 0..self.messages.len() {
                let draft = &self.messages[item];
                if draft.completed.is_none() && !draft.streamed.trim().is_empty() {
                    self.publish_text(item, draft.streamed.clone());
                }
            }
        }
    }

    pub(super) fn activity(
        &mut self,
        backend: &str,
        item_id: Option<String>,
        text: String,
        failed: bool,
    ) {
        let index = self.output.activity.len();
        self.output.record_activity(backend, text, failed);
        if index < self.output.activity.len() {
            self.streamed_activity = true;
            self.order.push(Piece::Activity { index, item_id });
        }
    }

    /// Separate the observed output that durable history places after a steer.
    /// Both segments are sealed after the turn, so their offsets can be rebuilt.
    pub(super) fn take_following(&mut self, item_ids: &FastSet<String>) -> Self {
        let mut after = Self::new(None);
        if item_ids.is_empty() {
            return after;
        }
        let mut moved = vec![None; self.messages.len()];
        self.items.retain(|id, index| {
            if !item_ids.contains(id) {
                return true;
            }
            let destination = after.messages.len();
            moved[*index] = Some(destination);
            after.items.insert(id.clone(), destination);
            after
                .messages
                .push(std::mem::take(&mut self.messages[*index]));
            false
        });
        self.completed_phases.retain(|&(item, phase)| {
            if let Some(item) = moved[item] {
                after.completed_phases.push((item, phase));
                false
            } else {
                true
            }
        });
        let mut activities = std::mem::take(&mut self.output.activity).into_iter();
        self.output.activity_offsets.clear();
        for piece in std::mem::take(&mut self.order) {
            match piece {
                Piece::Text { item, end } => {
                    if let Some(item) = moved[item] {
                        after.order.push(Piece::Text { item, end });
                    } else {
                        self.order.push(piece);
                    }
                }
                Piece::Activity { item_id, .. } => {
                    let owner = if item_id.as_ref().is_some_and(|id| item_ids.contains(id)) {
                        &mut after
                    } else {
                        &mut *self
                    };
                    let index = owner.output.activity.len();
                    owner
                        .output
                        .activity
                        .push(activities.next().expect("recorded activity text"));
                    owner.output.activity_offsets.push(0);
                    owner.order.push(Piece::Activity { index, item_id });
                }
            }
        }
        after
    }

    pub(super) fn checkpoint(&self) -> ReplyCheckpoint {
        ReplyCheckpoint {
            pieces: self.order.len(),
            activities: self.output.activity.len(),
            completed: self
                .messages
                .iter()
                .map(|draft| draft.completed.is_some())
                .collect(),
        }
    }

    pub(super) fn pending_draft(&self, retention: DraftRetention) -> io::Result<Value> {
        serde_json::to_value(PendingReply {
            input_id: self.input_id.expect("steer has a preceding input"),
            retention,
            items: self.items.clone(),
            messages: self.messages.clone(),
            order: self.order.clone(),
            activity: self.output.activity.clone(),
        })
        .map_err(io::Error::other)
    }

    pub(super) fn from_pending_draft(draft: Value) -> io::Result<(Self, DraftRetention)> {
        let PendingReply {
            input_id,
            retention,
            items,
            messages,
            order,
            activity,
        } = serde_json::from_value(draft).map_err(io::Error::other)?;
        let mut output = ProxyTranscript::new(ProxyOutputMode::Quiet);
        output.activity_offsets.resize(activity.len(), 0);
        output.activity = activity;
        Ok((
            Self {
                input_id: Some(input_id),
                output,
                terminal: false,
                completed_phases: Vec::new(),
                items,
                messages,
                order,
                last_item: None,
                streamed_activity: false,
                phases: Vec::new(),
            },
            retention,
        ))
    }

    /// Without delivery confirmation, only output settled before dispatch has
    /// a known owner. Retain an empty replacement if activity was streamed.
    pub(super) fn seal_before_steer(&mut self, before: &ReplyCheckpoint) -> bool {
        self.order.truncate(before.pieces);
        self.output.activity.truncate(before.activities);
        self.output.activity_offsets.truncate(before.activities);
        for (draft, &was_completed) in self.messages.iter_mut().zip(&before.completed) {
            if !was_completed {
                draft.completed = None;
            }
        }
        self.seal(false)
    }

    /// Prefer completed bodies and rebuild activity offsets. An unfinished
    /// draft may span a live steer and is kept at a history-confirmed boundary
    /// only after its items have been separated by ownership.
    pub(super) fn seal(&mut self, retain_drafts: bool) -> bool {
        let had_output = self.streamed_activity
            || !self.output.answer.is_empty()
            || !self.output.activity.is_empty();
        let mut positions = vec![0; self.messages.len()];
        let mut utf16 = 0;
        let mut last_item = None;
        self.output.answer.clear();
        self.phases.clear();
        for piece in &self.order {
            match *piece {
                Piece::Activity { index, .. } => self.output.activity_offsets[index] = utf16,
                Piece::Text { item, end } => {
                    let draft = &self.messages[item];
                    let start = positions[item];
                    positions[item] = end;
                    let text = match draft.body(retain_drafts) {
                        Some(text) if text != draft.streamed => {
                            if start == 0 {
                                text
                            } else {
                                ""
                            }
                        }
                        Some(_) => &draft.streamed[start..end],
                        None => "",
                    };
                    if text.is_empty() {
                        continue;
                    }
                    let preceding_end = utf16;
                    if last_item.is_some_and(|last| last != item) {
                        self.output.answer.push_str("\n\n");
                        utf16 += 2;
                    }
                    last_item = Some(item);
                    let start = utf16;
                    self.output.answer.push_str(text);
                    utf16 += text.encode_utf16().count();
                    if let Some(phase) = draft.phase {
                        if let Some(last) = self.phases.last_mut()
                            && last.end == preceding_end
                            && last.phase == phase
                        {
                            last.end = utf16;
                        } else {
                            self.phases.push(ProxyPhaseSpan {
                                start,
                                end: utf16,
                                phase,
                            });
                        }
                    }
                }
            }
        }
        had_output || !self.output.answer.is_empty()
    }

    pub(super) fn metadata(&self) -> ProxyReplyMetadata<'_> {
        ProxyReplyMetadata {
            activity: &self.output.activity,
            activity_offsets: Some(&self.output.activity_offsets),
            input_message_id: self.input_id,
            phases: &self.phases,
        }
    }

    pub(super) fn bind_input(&mut self, id: i64) {
        self.input_id = Some(id);
        self.output.bind_live_input(id);
    }

    pub(super) fn print_if_plain(&self) {
        if background::serve_live_streaming() || background::is_serve_sse_child() {
            return;
        }
        for activity in &self.output.activity {
            print_line(activity);
        }
        if !self.output.answer.trim().is_empty() {
            print_line(&self.output.answer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ProxyMessagePhase::{Commentary, FinalAnswer, PartialAnswer};

    #[test]
    fn proxy_reply_rebuilds_utf16_phases_and_offsets_after_steer_recovery() {
        let mut reply = Reply::new(Some(42));
        reply.start_message("progress".to_owned(), Commentary);
        reply.delta("progress".to_owned(), "Progress ");
        reply.activity(
            "codex",
            Some("before-tool".to_owned()),
            "[codex] tool first".to_owned(),
            false,
        );
        reply.delta("progress".to_owned(), "🧭");
        reply.complete_message("progress".to_owned(), "Progress 🧭", None);
        reply.complete_message("legacy".to_owned(), "Legacy", None);
        reply.complete_message("partial".to_owned(), "Partial", Some(PartialAnswer));
        reply.activity(
            "codex",
            Some("after-tool".to_owned()),
            "[codex] tool second".to_owned(),
            false,
        );
        reply.complete_message("final".to_owned(), "Final", Some(FinalAnswer));

        let (mut before, retention) =
            Reply::from_pending_draft(reply.pending_draft(DraftRetention::default()).unwrap())
                .unwrap();
        let mut after = before.take_following(
            &["partial", "after-tool", "final"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        );
        assert!(before.seal(retention.for_original_input()));
        assert!(after.seal(retention.for_turn));
        assert_eq!(before.output.answer, "Progress 🧭\n\nLegacy");
        assert_eq!(before.output.activity_offsets, [9]);
        assert_eq!(
            before.metadata().phases,
            [ProxyPhaseSpan {
                start: 0,
                end: 11,
                phase: Commentary
            }]
        );
        assert_eq!(after.output.answer, "Partial\n\nFinal");
        assert_eq!(after.output.activity_offsets, [7]);
        assert_eq!(
            after.metadata().phases,
            [
                ProxyPhaseSpan {
                    start: 0,
                    end: 7,
                    phase: PartialAnswer
                },
                ProxyPhaseSpan {
                    start: 9,
                    end: 14,
                    phase: FinalAnswer
                },
            ]
        );
    }
}
