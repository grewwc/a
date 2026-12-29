//! Tool-result preparation: inline/offload decisions, lossy overview sampling,
//! and raw current-round evidence.

use super::*;

/// Tools suited to imprecise overview where the middle can be trimmed line by line.
///
/// Every line of `read_file(_lines)` output can be exact evidence the agent may
/// need to cite in later judgments, so lossy middle sampling is not allowed; these
/// tools may only be offloaded to a session file after exceeding the inline limit,
/// keeping `path` + a stub in the model context.
pub(in crate::ai::driver::turn_runtime) fn supports_line_trim(tool_name: &str) -> bool {
    matches!(tool_name, "tree" | "ast_outline")
}

/// Sample structured overview output into head lines, keyword-matching middle lines,
/// and tail lines. Omitted lines are marked; no recovery archive is written here, so
/// callers must restrict this lossy projection to tools accepted by `supports_line_trim`.
pub(in crate::ai::driver::turn_runtime) fn line_trim_middle(content: &str) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();
    if total_lines <= 80 {
        return content.to_string();
    }

    let head_lines = 40usize;
    let tail_lines = 20usize;

    let mut head = Vec::with_capacity(head_lines);
    for line in lines.iter().take(head_lines) {
        head.push(*line);
    }
    let tail_start = total_lines.saturating_sub(tail_lines);
    let mut tail = Vec::with_capacity(tail_lines);
    if tail_start > head_lines {
        for line in lines.iter().skip(tail_start) {
            tail.push(*line);
        }
    }

    // Sample up to 8 lines from the middle (head_lines..tail_start) by keyword
    let mut key_lines: Vec<(usize, &str)> = Vec::new();
    if tail_start > head_lines {
        for (i, line) in lines.iter().enumerate().take(tail_start).skip(head_lines) {
            let lower = line.to_ascii_lowercase();
            let important = lower.contains("error")
                || lower.contains("fail")
                || lower.contains("panic")
                || lower.contains("warn")
                || lower.contains("todo")
                || lower.contains("fixme")
                || lower.contains("//!")
                || lower.contains("///")
                || lower.starts_with("fn ")
                || lower.starts_with("pub fn ")
                || lower.starts_with("impl ")
                || lower.starts_with("struct ")
                || lower.starts_with("trait ")
                || lower.starts_with("enum ")
                || lower.starts_with("#[")
                || lower.contains(": error")
                || lower.contains(": warning");
            if important {
                key_lines.push((i, *line));
                if key_lines.len() >= 8 {
                    break;
                }
            }
        }
    }

    let omitted_count = total_lines.saturating_sub(head_lines + tail.len());
    let mut out = String::with_capacity(content.len() / 2);
    for line in &head {
        out.push_str(line);
        out.push('\n');
    }
    if !key_lines.is_empty() {
        out.push_str(&format!(
            "\n... [middle trimmed: {} lines folded; key-match samples below]\n",
            omitted_count.saturating_sub(key_lines.len())
        ));
        for (idx, line) in &key_lines {
            out.push_str(&format!("L{idx}: {line}\n"));
        }
        out.push_str("...\n");
    } else {
        out.push_str(&format!(
            "\n... [middle trimmed: {} lines folded]\n",
            omitted_count
        ));
    }
    for line in &tail {
        out.push_str(line);
        out.push('\n');
    }
    out
}

pub(in crate::ai::driver::turn_runtime) fn prepare_tool_result(
    app: &App,
    tool_name: &str,
    content: &str,
) -> PreparedToolResult {
    let inline_limit = max_tool_result_inline_chars(&app.current_model);
    let char_count = content.chars().count();
    if char_count <= MAX_TOOL_RESULT_LINE_TRIM_CHARS {
        return PreparedToolResult {
            content_for_model: content.to_string(),
            content_for_terminal: build_terminal_preview(tool_name, content),
        };
    }

    if char_count <= inline_limit && supports_line_trim(tool_name) {
        let trimmed = line_trim_middle(content);
        // Count characters only if trimming first reduces the byte length; added
        // sample labels can change byte and character savings independently.
        if trimmed.len() < content.len() && trimmed.chars().count() < char_count {
            return PreparedToolResult {
                content_for_model: trimmed,
                content_for_terminal: build_terminal_preview(tool_name, content),
            };
        }
    }

    if char_count <= inline_limit {
        return PreparedToolResult {
            content_for_model: content.to_string(),
            content_for_terminal: build_terminal_preview(tool_name, content),
        };
    }

    let summary = summarize_large_tool_output(content);
    // Archive the exact original output, not a re-serialized JSON body: the
    // parsable summary may drop duplicate keys or change numeric spelling, but
    // the recovery file must return the tool's bytes unchanged.
    let path = match write_tool_overflow_file(app, tool_name, content) {
        Ok(path) => path,
        Err(_) => {
            // Fail closed: with no recoverable archive the model keeps the
            // original output instead of a summary-only stub that silently
            // drops exact evidence for the rest of the turn.
            return PreparedToolResult {
                content_for_model: content.to_string(),
                content_for_terminal: build_terminal_preview(tool_name, content),
            };
        }
    };
    let content_for_model = build_model_overflow_stub(Some(&path), &summary);
    let content_for_terminal = format!(
        "{}\n[Saved full output to {}]\n",
        build_terminal_preview(
            tool_name,
            &tail_chars(&summary.body, TOOL_OVERFLOW_PREVIEW_CHARS)
        ),
        path.display()
    );

    PreparedToolResult {
        content_for_model,
        content_for_terminal,
    }
}

/// Prepare a just-produced tool result with the same stable preview / overflow
/// stub the stored path uses. Oversized output is offloaded at insertion time
/// only when the explicit-prune authorization allows it now: unregistered,
/// `Never`, and un-integrated `AfterIntegration` results keep their raw text
/// for the parent. Offloaded messages stay stable so later pruning never has
/// to rewrite them and the request prefix remains reusable by provider prompt
/// caches across rounds.
pub(in crate::ai::driver::turn_runtime) fn prepare_recent_tool_result(
    app: &App,
    tool_name: &str,
    content: &str,
) -> PreparedToolResult {
    let prepared = prepare_tool_result(app, tool_name, content);
    // Medium results stay lossless for the round that produced them; only the
    // oversized offload boundary is fixed at insertion time so later pruning
    // never has to rewrite this message.
    if content.chars().count() <= max_tool_result_inline_chars(&app.current_model) {
        return PreparedToolResult {
            content_for_model: content.to_string(),
            content_for_terminal: prepared.content_for_terminal,
        };
    }
    let authorization =
        crate::ai::driver::commands::session::current_prune_authorization(app);
    if crate::ai::history::compress::tool_result_allows_immediate_offload(
        tool_name,
        content,
        &authorization,
    ) {
        prepared
    } else {
        PreparedToolResult {
            content_for_model: content.to_string(),
            content_for_terminal: prepared.content_for_terminal,
        }
    }
}
