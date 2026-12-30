use std::{
    io::{self, Read},
    path::Path,
    time::{Duration, Instant},
};

use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use super::super::compress;
use super::super::compress::{
    COMPRESSED_TOOL_EVIDENCE_MARKER, INCREMENTAL_SUMMARY_PREFIX,
    PERSISTED_ANSWER_REASONING_REPLAY_PREFIX, PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX,
    PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX, PERSISTED_REASONING_REPLAY_PREFIX,
};
use super::super::tool_guidance::ToolGuidanceFilter;
use super::super::types::{
    Message, PROXY_INPUT_IMAGES_ORIGIN, PROXY_SIDE_NOTE_ORIGIN, PROXY_TRANSCRIPT_ORIGIN,
    ROLE_INTERNAL_NOTE, RUNTIME_DERIVED_ASSISTANT_ORIGIN,
};
use super::connection::{
    open_history_db, open_history_db_with_busy_timeout, sqlite_error, with_cached_read_conn,
};
use super::migrations::init_history_schema;
use super::revision::{
    bump_history_revision, clear_context_snapshot_compression_state, history_generation,
};
use super::store::{
    RecentTurnWindow, decode_message_content, decode_tool_calls, read_messages_since_id,
    read_messages_with_sql, read_messages_with_sql_params,
};
use super::{ContextHistory, SnapshotReadMeta, SnapshotStamp};
use aios_kernel::flock::with_session_state_lock_until;

fn canonical_projection_visibility_sql(
    origin_param: &str,
    side_note_param: &str,
    images_param: &str,
) -> String {
    format!(
        "(reasoning_content IS NULL OR (
             reasoning_content <> {origin_param}
             AND (role <> 'user'
                  OR (substr(reasoning_content, 1, length({side_note_param})) <> {side_note_param}
                      AND substr(reasoning_content, 1, length({images_param})) <> {images_param}))
         ))"
    )
}

fn read_projected_canonical_messages_after_id(
    conn: &Connection,
    after_id: i64,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let visibility_sql = canonical_projection_visibility_sql("?2", "?3", "?4");
    let sql = format!(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content, source_model,
                reasoning_source_route
         FROM messages
         WHERE id > ?1 AND {visibility_sql}
         ORDER BY id ASC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(
        params![
            after_id,
            PROXY_TRANSCRIPT_ORIGIN,
            PROXY_SIDE_NOTE_ORIGIN,
            PROXY_INPUT_IMAGES_ORIGIN,
        ],
        |row| {
            let role: String = row.get(0)?;
            let content: String = row.get(1)?;
            let tool_calls: Option<String> = row.get(2)?;
            let tool_call_id: Option<String> = row.get(3)?;
            let reasoning_content: Option<String> = row.get(4)?;
            let source_model: Option<String> = row.get(5)?;
            let source_route: Option<String> = row.get(6)?;
            Ok((
                Message {
                    role,
                    content: decode_message_content(&content),
                    tool_calls: decode_tool_calls(tool_calls.as_deref()),
                    tool_call_id,
                    reasoning_content,
                },
                source_model,
                source_route,
            ))
        },
    )?;

    // Task reports are canonical display metadata, never model context.
    let mut rows_out = Vec::new();
    for row in rows {
        let (mut message, source_model, source_route) = row?;
        if crate::ai::tools::task_tools::TaskReport::is_message_metadata(&message) {
            message.reasoning_content = None;
        }
        rows_out.push((message, source_model, source_route));
    }
    // One pass over the whole tail so the most recent tool groups keep their
    // narration while older ones stay tightly capped.
    Ok(compress::sanitize_projected_canonical_rows(rows_out))
}

/// Append the canonical messages that survive a truncation but lie past the
/// retained snapshot watermark, so the snapshot covers the whole surviving
/// prefix and `snapshot_is_current` holds on the next turn.
///
/// Truncation already deleted everything past the cutoff, so every row after
/// the watermark belongs to the surviving history. The appended rows use the
/// same persisted projection as a freshly written snapshot; guidance filtering
/// still runs whenever the projection is served.
pub(super) fn extend_context_snapshot_through_latest(conn: &Connection) -> io::Result<()> {
    let snapshot: Option<(i64, i64)> = conn
        .query_row(
            "SELECT source_message_id, snapshot_revision
             FROM context_snapshot WHERE singleton = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let Some((watermark, snapshot_revision)) = snapshot else {
        return Ok(());
    };
    // Rewinds invalidate reuse even when no canonical tail survives.
    clear_context_snapshot_compression_state(conn)?;
    let latest: i64 = conn
        .query_row("SELECT COALESCE(MAX(id), 0) FROM messages", [], |row| {
            row.get(0)
        })
        .map_err(|error| io::Error::other(error.to_string()))?;
    if latest <= watermark {
        return Ok(());
    }
    let next_snapshot_revision = snapshot_revision
        .checked_add(1)
        .ok_or_else(|| io::Error::other("context snapshot revision overflow"))?;
    let tail = read_projected_canonical_messages_after_id(conn, watermark)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let next_position: i64 = conn
        .query_row(
            "SELECT COALESCE(MAX(position) + 1, 0) FROM context_messages",
            [],
            |row| row.get(0),
        )
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut stmt = conn
        .prepare(
            "INSERT INTO context_messages
                (position, role, content, tool_calls, tool_call_id, reasoning_content)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .map_err(|error| io::Error::other(error.to_string()))?;
    for (offset, message) in tail.iter().enumerate() {
        let content = serde_json::to_string(&message.content)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let tool_calls = message
            .tool_calls
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|error| io::Error::other(error.to_string()))?;
        stmt.execute(params![
            next_position + offset as i64,
            message.role,
            content,
            tool_calls,
            message.tool_call_id,
            message.reasoning_content,
        ])
        .map_err(|error| io::Error::other(error.to_string()))?;
    }
    drop(stmt);
    conn.execute(
        "UPDATE context_snapshot
         SET source_message_id = ?1,
             snapshot_revision = ?2
         WHERE singleton = 1",
        params![latest, next_snapshot_revision],
    )
    .map_err(|error| io::Error::other(error.to_string()))?;
    Ok(())
}
pub(in crate::ai) fn read_context_history_sqlite(
    path: &Path,
    projection_fingerprint: &str,
) -> io::Result<ContextHistory> {
    with_cached_read_conn(path, Duration::from_secs(2), |conn| {
        read_context_history_on_conn(conn, projection_fingerprint)
    })
}

/// Return `true` only when persisted-size upper bounds prove that rebuilding the
/// context projection cannot trigger automatic compaction.
///
/// For image-free content, stored JSON is at least as large as the billable
/// decoded fields, and counting every `user` row includes runtime-synthetic
/// users. Images use a nominal in-memory charge that raw JSON cannot safely
/// upper-bound, so any potential image marker forces the exact path. Guidance
/// filtering and persisted-message sanitization can only remove or shrink
/// the billable values. Rows with runtime metadata or rendered summary sources
/// use the exact Rust billing helper because their request-visible fields differ
/// from the stored JSON. Raw tool state may overstate the projection when a
/// tool batch has no matching result or its reasoning is deferred. Rebill the
/// canonical tail when its tool state can change the preflight decision.
pub(in crate::ai) fn context_projection_within_compaction_limits_sqlite(
    path: &Path,
    projection_fingerprint: &str,
    history_max_chars: usize,
    max_user_turns: usize,
    max_compressed_tool_evidence_chars: usize,
) -> io::Result<bool> {
    with_cached_read_conn(path, Duration::from_secs(2), |conn| {
        init_history_schema(conn)?;
        let tx = conn
            .transaction()
            .map_err(|error| io::Error::other(error.to_string()))?;
        let canonical_generation = history_generation(&tx)?;
        let snapshot_source = tx
            .query_row(
                "SELECT source_message_id, source_generation, projection_fingerprint
                 FROM context_snapshot WHERE singleton = 1",
                [],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()
            .map_err(|error| io::Error::other(error.to_string()))?
            .filter(|(_, generation, fingerprint)| {
                *generation == canonical_generation && fingerprint == projection_fingerprint
            })
            .map(|(source_message_id, _, _)| source_message_id);
        let after_id = snapshot_source.unwrap_or(0);
        // Canonical assistant answers retain encrypted replay and runtime
        // provenance for request replay; the outer query excludes all persisted
        // reasoning replay from the history size budget.
        let visibility_sql = canonical_projection_visibility_sql("?10", "?11", "?12");
        let canonical_tail_sql = format!(
            "SELECT role, content, tool_calls,
                    CASE WHEN role = 'assistant'
                             AND (tool_calls IS NULL OR tool_calls = '[]')
                             AND reasoning_content <> ?5
                             AND substr(reasoning_content, 1, length(?6)) <> ?6
                         THEN NULL ELSE reasoning_content END AS reasoning_content,
                    1 AS is_canonical
             FROM messages WHERE id > ?3 AND {visibility_sql}"
        );
        let projection_sql = if snapshot_source.is_some() {
            format!(
                "SELECT role, content, tool_calls, reasoning_content, 0 AS is_canonical FROM context_messages
                 UNION ALL {canonical_tail_sql}"
            )
        } else {
            canonical_tail_sql
        };
        let sql = format!(
            "SELECT
                 COALESCE(SUM(CASE WHEN role = 'user' THEN 1 ELSE 0 END), 0),
                 COALESCE(SUM(stored_message_chars), 0),
                 COALESCE(SUM(CASE
                     WHEN role = ?1 AND instr(content, ?2) > 0 THEN
                         length(content)
                         + COALESCE(length(tool_calls), 0)
                         + COALESCE(length(reasoning_content), 0)
                     ELSE 0
                 END), 0),
                 COALESCE(SUM(CASE
                     WHEN instr(content, 'data:image/') > 0
                         OR instr(content, '\"image_url\"') > 0
                         OR (
                             instr(content, '\"reference\"') > 0
                             AND instr(content, '\"image\"') > 0
                         )
                     THEN 1
                     ELSE 0
                 END), 0),
                 COALESCE(SUM(stored_message_chars) FILTER (WHERE is_canonical), 0),
                 COALESCE(SUM(COALESCE(length(tool_calls), 0) + billed_reasoning_chars)
                     FILTER (WHERE is_canonical AND role = 'assistant'
                             AND tool_calls IS NOT NULL AND tool_calls <> '[]'), 0)
             FROM (
                 SELECT *, CASE
                         WHEN instr(reasoning_content, 'runtime-origin:') = 1
                              OR ((role = 'system' OR role = ?1)
                                  AND instr(content, ?9) > 0)
                         THEN 0
                         ELSE length(content) + COALESCE(length(tool_calls), 0)
                              + billed_reasoning_chars
                     END AS stored_message_chars
                 FROM (
                     SELECT *, CASE WHEN role = 'assistant'
                                         AND (substr(reasoning_content, 1, length(?4)) = ?4
                                              OR substr(reasoning_content, 1, length(?6)) = ?6
                                              OR substr(reasoning_content, 1, length(?7)) = ?7
                                              OR substr(reasoning_content, 1, length(?8)) = ?8)
                                    THEN 0 ELSE COALESCE(length(reasoning_content), 0) END
                               AS billed_reasoning_chars
                     FROM ({projection_sql})
                 )
             )"
        );
        let projection_params = params![
            ROLE_INTERNAL_NOTE,
            COMPRESSED_TOOL_EVIDENCE_MARKER,
            after_id,
            PERSISTED_ANSWER_REASONING_REPLAY_PREFIX,
            RUNTIME_DERIVED_ASSISTANT_ORIGIN,
            PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX,
            PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX,
            PERSISTED_REASONING_REPLAY_PREFIX,
            INCREMENTAL_SUMMARY_PREFIX,
            PROXY_TRANSCRIPT_ORIGIN,
            PROXY_SIDE_NOTE_ORIGIN,
            PROXY_INPUT_IMAGES_ORIGIN,
        ];
        let (
            user_rows,
            mut stored_chars,
            compressed_tool_evidence_chars,
            potential_image_rows,
            mut canonical_chars,
            canonical_tool_state_chars,
        ) = tx
            .query_row(&sql, projection_params, |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            })
            .map_err(|error| io::Error::other(error.to_string()))?;

        // The main query leaves these rows at zero so the existing Rust billing
        // rules can account for cleared metadata, replayed reminders, and summary
        // source locators without duplicating those rules in SQL.
        let special_sql = format!(
            "SELECT role, content, tool_calls, reasoning_content, is_canonical
             FROM ({projection_sql})
             WHERE instr(reasoning_content, 'runtime-origin:') = 1
                OR ((role = 'system' OR role = ?1) AND instr(content, ?9) > 0)"
        );
        let mut special_stmt = tx
            .prepare(&special_sql)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let special_rows = special_stmt
            .query_map(projection_params, |row| {
                let role: String = row.get(0)?;
                let content: String = row.get(1)?;
                let tool_calls: Option<String> = row.get(2)?;
                Ok((
                    Message {
                        role,
                        content: decode_message_content(&content),
                        tool_calls: decode_tool_calls(tool_calls.as_deref()),
                        tool_call_id: None,
                        reasoning_content: row.get(3)?,
                    },
                    row.get::<_, i64>(4)? != 0,
                ))
            })
            .map_err(|error| io::Error::other(error.to_string()))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|error| io::Error::other(error.to_string()))?;
        drop(special_stmt);
        for (message, is_canonical) in special_rows {
            let chars = i64::try_from(compress::message_history_budget_chars(&message))
                .map_err(|error| io::Error::other(error.to_string()))?;
            stored_chars = stored_chars
                .checked_add(chars)
                .ok_or_else(|| io::Error::other("context char accounting overflow"))?;
            if is_canonical {
                canonical_chars = canonical_chars
                    .checked_add(chars)
                    .ok_or_else(|| io::Error::other("canonical char accounting overflow"))?;
            }
        }

        let within =
            |value: i64, limit: usize| usize::try_from(value).is_ok_and(|value| value <= limit);
        if !within(user_rows, max_user_turns)
            || !within(
                compressed_tool_evidence_chars,
                max_compressed_tool_evidence_chars,
            )
            || potential_image_rows != 0
        {
            return Ok(false);
        }
        if history_max_chars == 0 {
            return Ok(true);
        }

        let fits = if within(stored_chars, history_max_chars) {
            true
        } else if canonical_tool_state_chars > 0
            && within(stored_chars - canonical_tool_state_chars, history_max_chars)
        {
            let tail = read_projected_canonical_messages_after_id(&tx, after_id)
                .map_err(|error| io::Error::other(error.to_string()))?;
            let snapshot_chars = stored_chars - canonical_chars;
            usize::try_from(snapshot_chars)
                .ok()
                .and_then(|chars| chars.checked_add(compress::messages_history_budget_chars(&tail)))
                .is_some_and(|chars| chars <= history_max_chars)
        } else {
            false
        };
        tx.commit()
            .map_err(|error| io::Error::other(error.to_string()))?;
        Ok(fits)
    })
}

fn read_context_history_on_conn(
    conn: &mut Connection,
    projection_fingerprint: &str,
) -> io::Result<ContextHistory> {
    init_history_schema(conn)?;
    let tx = conn
        .transaction()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let canonical_generation = history_generation(&tx)?;
    let latest_message_id = tx
        .query_row("SELECT COALESCE(MAX(id), 0) FROM messages", [], |row| {
            row.get::<_, i64>(0)
        })
        .map_err(|error| io::Error::other(error.to_string()))?;
    let snapshot = tx
        .query_row(
            "SELECT source_message_id, source_generation, projection_fingerprint,
                    snapshot_revision, compression_state
             FROM context_snapshot WHERE singleton = 1",
            [],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, Option<String>>(4)?,
                ))
            },
        )
        .optional()
        .map_err(|error| io::Error::other(error.to_string()))?;
    // The epoch belongs to the physical singleton, including a snapshot that
    // the read policy rejects. Generation always comes from canonical metadata.
    let snapshot_revision = snapshot.as_ref().map_or(0, |snapshot| snapshot.3);
    let snapshot_stamp = SnapshotStamp {
        canonical_generation,
        snapshot_revision,
    };
    let snapshot = snapshot.filter(|(_, generation, fingerprint, _, _)| {
        *generation == canonical_generation && fingerprint == projection_fingerprint
    });

    let (mut messages, after_id, mut snapshot_meta) =
        if let Some((source_message_id, _, fingerprint, _, compression_state)) = snapshot {
            let messages = read_messages_with_sql(
                &tx,
                "SELECT role, content, tool_calls, tool_call_id, reasoning_content
                     FROM context_messages ORDER BY position ASC",
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
            let meta = SnapshotReadMeta {
                source_message_id,
                message_count: messages.len(),
                projection_fingerprint: fingerprint,
                compression_state,
                guidance_unchanged: true,
            };
            (messages, source_message_id, Some(meta))
        } else {
            (Vec::new(), 0, None)
        };
    let canonical_tail = read_projected_canonical_messages_after_id(&tx, after_id)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let projected_tail_is_empty = canonical_tail.is_empty();
    messages.extend(canonical_tail);
    tx.commit()
        .map_err(|error| io::Error::other(error.to_string()))?;

    // Apply the turn boundary only after the canonical tail is merged. A new
    // real user in that tail expires guidance from the persisted snapshot.
    let original_len = messages.len();
    let mut guidance = ToolGuidanceFilter::new(&messages);
    messages.retain(|message| guidance.keep(message));
    let guidance_unchanged = messages.len() == original_len;
    if let Some(meta) = snapshot_meta.as_mut() {
        meta.guidance_unchanged = guidance_unchanged;
    }
    // Hidden proxy rows advance the physical watermark without changing the
    // projection. Any visible canonical row makes the tail non-empty and still
    // invalidates the snapshot, including rows appended after hidden rows.
    let snapshot_is_current =
        snapshot_meta.is_some() && projected_tail_is_empty && guidance_unchanged;
    Ok(ContextHistory {
        messages,
        source_message_id: latest_message_id,
        canonical_generation,
        snapshot_revision,
        snapshot_stamp,
        snapshot_meta,
        snapshot_is_current,
    })
}

#[cfg(test)]
#[test]
fn proxy_uploaded_prompt_does_not_count_as_a_native_turn() {
    use super::super::types::user_input_turn_count;

    let mut conn = Connection::open_in_memory().unwrap();
    init_history_schema(&conn).unwrap();
    let binding = format!(
        r#"{PROXY_INPUT_IMAGES_ORIGIN}[{{"name":"shot.png","asset":"attachments/capture/0.png"}}]"#
    );
    conn.execute(
        "INSERT INTO messages (role, content, reasoning_content)
         VALUES ('user', ?1, NULL), ('user', ?2, ?3)",
        params![
            serde_json::json!("native question").to_string(),
            serde_json::json!("Review [[image:shot.png]]").to_string(),
            binding,
        ],
    )
    .unwrap();

    let history = read_context_history_on_conn(&mut conn, "proxy-uploads").unwrap();
    assert_eq!(user_input_turn_count(&history.messages), 1);
    assert_eq!(history.messages.len(), 1);
    assert_eq!(history.messages[0].content, "native question");
}

/// Atomically replace the rebuildable context snapshot. If canonical is rewritten (rewind/clear, etc.) after the snapshot was read,
/// the generation changes and the stale result is rejected; an ordinary concurrent append does not change the generation, and its
/// message id is greater than the passed watermark, so a later read merges it back as the tail.
pub(in crate::ai) fn write_context_snapshot_sqlite(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
) -> io::Result<bool> {
    write_context_snapshot_sqlite_with_busy_timeout(
        path,
        messages,
        source_message_id,
        canonical_generation,
        projection_fingerprint,
        Duration::from_secs(5),
    )
}

pub(in crate::ai) fn write_context_snapshot_sqlite_with_busy_timeout(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
    busy_timeout: Duration,
) -> io::Result<bool> {
    write_context_snapshot_sqlite_with_revision(
        path,
        messages,
        source_message_id,
        canonical_generation,
        projection_fingerprint,
        None,
        None,
        busy_timeout,
    )
    .map(|stamp| stamp.is_some())
}

/// Replace a snapshot only when it is still the snapshot the caller read.
/// Competing snapshot mutations advance this revision, so stale mechanical work
/// cannot overwrite a newer LLM summary. A plain canonical tail remains
/// mergeable; extending a current snapshot through that tail also advances the
/// revision and conservatively rejects work based on the older snapshot.
pub(in crate::ai) fn write_context_snapshot_sqlite_if_revision(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
    expected_snapshot_revision: i64,
    busy_timeout: Duration,
) -> io::Result<bool> {
    write_context_snapshot_sqlite_if_stamp(
        path,
        messages,
        source_message_id,
        projection_fingerprint,
        SnapshotStamp {
            canonical_generation,
            snapshot_revision: expected_snapshot_revision,
        },
        None,
        busy_timeout,
    )
    .map(|stamp| stamp.is_some())
}

/// Atomically persist a projection and its compression certificate if both
/// canonical lineage and physical snapshot epoch still match the read stamp.
pub(in crate::ai) fn write_context_snapshot_sqlite_if_stamp(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    projection_fingerprint: &str,
    expected: SnapshotStamp,
    compression_state: Option<&str>,
    busy_timeout: Duration,
) -> io::Result<Option<SnapshotStamp>> {
    write_context_snapshot_sqlite_with_revision(
        path,
        messages,
        source_message_id,
        expected.canonical_generation,
        projection_fingerprint,
        Some(expected.snapshot_revision),
        compression_state,
        busy_timeout,
    )
}

enum ContextSnapshotCommit {
    Stored(SnapshotStamp),
    Stale,
    Recapture,
}

fn write_context_snapshot_sqlite_with_revision(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
    expected_snapshot_revision: Option<i64>,
    compression_state: Option<&str>,
    busy_timeout: Duration,
) -> io::Result<Option<SnapshotStamp>> {
    let deadline = Instant::now() + busy_timeout;
    // Recapturing preparation must not restart the contention wait budget.
    loop {
        let Some(prepared) = prepare_context_snapshot_write(
            path,
            messages,
            canonical_generation,
            expected_snapshot_revision,
            deadline,
        )?
        else {
            return Ok(None);
        };
        let outcome = with_session_state_lock_until(path, deadline, || {
            let remaining = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1));
            let mut conn = open_history_db_with_busy_timeout(path, remaining)?;
            init_history_schema(&conn)?;
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|error| sqlite_error(path, "begin context snapshot transaction", error))?;
            if history_generation(&tx)? != canonical_generation {
                return Ok(ContextSnapshotCommit::Stale);
            }
            let current = read_context_snapshot_state(&tx, path)?;
            let current_snapshot_revision = current.as_ref().map_or(0, |state| state.revision);
            if expected_snapshot_revision
                .is_some_and(|expected| expected != current_snapshot_revision)
            {
                return Ok(ContextSnapshotCommit::Stale);
            }
            if current != prepared.current
                || read_context_snapshot_ring_state(&tx, path)? != prepared.ring
            {
                // Capture the replacement fallback again without holding the writer
                // lock; a still-valid caller must not fail merely because it raced.
                return Ok(ContextSnapshotCommit::Recapture);
            }
            let stamp = SnapshotStamp {
                canonical_generation,
                snapshot_revision: current_snapshot_revision
                    .checked_add(1)
                    .ok_or_else(|| io::Error::other("context snapshot revision overflow"))?,
            };

            archive_context_snapshot(&tx, path, &prepared, canonical_generation)?;
            prune_context_snapshot_history(&tx, path)?;
            tx.execute("DELETE FROM context_messages", [])
                .map_err(|error| sqlite_error(path, "clear context_messages", error))?;
            insert_context_messages(&tx, path, &prepared.messages)?;
            let compression_state = compression_state.filter(|_| prepared.guidance_unchanged);
            tx.execute(
                "INSERT INTO context_snapshot
                (singleton, source_message_id, source_generation, projection_fingerprint,
                 snapshot_revision, compression_state)
             VALUES (1, ?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(singleton) DO UPDATE SET
                source_message_id = excluded.source_message_id,
                source_generation = excluded.source_generation,
                projection_fingerprint = excluded.projection_fingerprint,
                snapshot_revision = excluded.snapshot_revision,
                compression_state = excluded.compression_state",
                params![
                    source_message_id,
                    canonical_generation,
                    projection_fingerprint,
                    stamp.snapshot_revision,
                    compression_state,
                ],
            )
            .map_err(|error| sqlite_error(path, "upsert context_snapshot", error))?;
            bump_history_revision(&tx)?;
            tx.commit().map_err(|error| {
                sqlite_error(path, "commit context snapshot transaction", error)
            })?;
            Ok(ContextSnapshotCommit::Stored(stamp))
        })?;
        match outcome {
            ContextSnapshotCommit::Stored(stamp) => return Ok(Some(stamp)),
            ContextSnapshotCommit::Stale => return Ok(None),
            ContextSnapshotCommit::Recapture => {
                if Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "context snapshot preparation did not stabilize before the contention deadline",
                    ));
                }
            }
        }
    }
}

/// Capture one SQLite read snapshot, then release it before gzip and JSON work.
/// The short setup lock only creates/migrates the database. Capture uses the
/// read pool; commit checks out a write connection under the session lock so a
/// concurrent rollback cannot leave a writer attached to an old inode.
fn prepare_context_snapshot_write(
    path: &Path,
    messages: &[Message],
    canonical_generation: i64,
    expected_snapshot_revision: Option<i64>,
    deadline: Instant,
) -> io::Result<Option<PreparedContextSnapshot>> {
    with_session_state_lock_until(path, deadline, || {
        let remaining = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_millis(1));
        let conn = open_history_db_with_busy_timeout(path, remaining)?;
        init_history_schema(&conn)?;
        Ok(())
    })?;
    let remaining = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(1));
    let Some((current, ring, archive_messages)) = with_cached_read_conn(path, remaining, |conn| {
        conn.busy_timeout(
            deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1)),
        )
        .map_err(|error| sqlite_error(path, "set context snapshot read timeout", error))?;
        let tx = conn
            .transaction()
            .map_err(|error| sqlite_error(path, "begin context snapshot read", error))?;
        if history_generation(&tx)? != canonical_generation {
            return Ok(None);
        }
        let current = read_context_snapshot_state(&tx, path)?;
        if expected_snapshot_revision
            .is_some_and(|expected| expected != current.as_ref().map_or(0, |state| state.revision))
        {
            return Ok(None);
        }
        let ring = read_context_snapshot_ring_state(&tx, path)?;
        let archive_messages = if current.as_ref().is_some_and(|state| {
            state.source_generation == canonical_generation
                && !ring.iter().any(|entry| {
                    entry.has_payload && entry.source_message_id >= state.source_message_id
                })
        }) {
            Some(read_archived_context_messages(&tx, path)?)
        } else {
            None
        };
        tx.commit()
            .map_err(|error| sqlite_error(path, "finish context snapshot read", error))?;
        Ok(Some((current, ring, archive_messages)))
    })?
    else {
        return Ok(None);
    };

    #[cfg(test)]
    SNAPSHOT_PREPARATION_HOOK.with(|hook| {
        if let Some(probe) = hook.take() {
            probe(path);
        }
    });
    let archive_payload = archive_messages
        .as_deref()
        .map(encode_context_history_payload)
        .transpose()?;
    let (messages, guidance_unchanged) = prepare_context_messages(messages)?;
    Ok(Some(PreparedContextSnapshot {
        current,
        ring,
        archive_payload,
        messages,
        guidance_unchanged,
    }))
}

#[cfg(test)]
std::thread_local! {
    static SNAPSHOT_PREPARATION_HOOK: std::cell::Cell<Option<fn(&Path)>> = const {
        std::cell::Cell::new(None)
    };
}

#[derive(PartialEq, Eq)]
struct ContextSnapshotState {
    source_message_id: i64,
    source_generation: i64,
    fingerprint: String,
    revision: i64,
    compression_state: Option<String>,
}

#[derive(PartialEq, Eq)]
struct ContextSnapshotRingEntry {
    snapshot_id: i64,
    source_message_id: i64,
    fingerprint: String,
    has_payload: bool,
}

struct PreparedContextSnapshot {
    current: Option<ContextSnapshotState>,
    ring: Vec<ContextSnapshotRingEntry>,
    archive_payload: Option<Vec<u8>>,
    messages: Vec<ArchivedContextMessage>,
    guidance_unchanged: bool,
}

fn read_context_snapshot_state(
    conn: &Connection,
    path: &Path,
) -> io::Result<Option<ContextSnapshotState>> {
    conn.query_row(
        "SELECT source_message_id, source_generation, projection_fingerprint,
                snapshot_revision, compression_state
         FROM context_snapshot WHERE singleton = 1",
        [],
        |row| {
            Ok(ContextSnapshotState {
                source_message_id: row.get(0)?,
                source_generation: row.get(1)?,
                fingerprint: row.get(2)?,
                revision: row.get(3)?,
                compression_state: row.get(4)?,
            })
        },
    )
    .optional()
    .map_err(|error| sqlite_error(path, "read context snapshot state", error))
}

fn read_context_snapshot_ring_state(
    conn: &Connection,
    path: &Path,
) -> io::Result<Vec<ContextSnapshotRingEntry>> {
    let mut stmt = conn
        .prepare(
            "SELECT snapshot_id, source_message_id, projection_fingerprint, payload IS NOT NULL
             FROM context_snapshot_history ORDER BY snapshot_id",
        )
        .map_err(|error| sqlite_error(path, "prepare context snapshot ring state", error))?;
    stmt.query_map([], |row| {
        Ok(ContextSnapshotRingEntry {
            snapshot_id: row.get(0)?,
            source_message_id: row.get(1)?,
            fingerprint: row.get(2)?,
            has_payload: row.get(3)?,
        })
    })
    .map_err(|error| sqlite_error(path, "read context snapshot ring state", error))?
    .collect::<Result<Vec<_>, _>>()
    .map_err(|error| sqlite_error(path, "read context snapshot ring state", error))
}

/// Number of replaced snapshots kept as rewind fallbacks.
///
/// Each entry holds one projection: the compressed prefix plus whatever raw
/// tail a retained rewind appended, stored as one gzip payload so a fallback
/// keeps a single compressed copy instead of every projection row. The ring is
/// therefore bounded in entries rather than bytes.
const CONTEXT_SNAPSHOT_HISTORY_KEEP: usize = 8;

/// Move the snapshot being replaced into the bounded rewind ring.
///
/// A rewind that cuts before the newest snapshot's watermark cannot reuse it,
/// but an older projection whose watermark still survives can serve as the
/// prefix. Keeping several turn boundaries lets consecutive rewinds stay fast
/// instead of recompressing the whole canonical history.
fn archive_context_snapshot(
    conn: &Connection,
    path: &Path,
    prepared: &PreparedContextSnapshot,
    canonical_generation: i64,
) -> io::Result<()> {
    let Some(current) = &prepared.current else {
        return Ok(());
    };
    if current.source_generation != canonical_generation {
        // A canonical rewrite already invalidated the projection; it cannot
        // prove coverage of any surviving prefix, and neither can older rows.
        conn.execute("DELETE FROM context_snapshot_history", [])
            .map_err(|error| sqlite_error(path, "clear context_snapshot_history", error))?;
        return Ok(());
    }
    // The ring keeps increasingly covered prefixes; repeated or older watermarks
    // do not add an earlier rewind boundary.
    // A row without a payload cannot be promoted (for example one written by a
    // build that predates payloads); drop it first so it neither blocks a new
    // archive nor takes a ring slot.
    conn.execute(
        "DELETE FROM context_snapshot_history WHERE payload IS NULL",
        [],
    )
    .map_err(|error| sqlite_error(path, "drop unpromotable ring entries", error))?;
    let Some(payload) = &prepared.archive_payload else {
        return Ok(());
    };
    conn.execute(
        "INSERT INTO context_snapshot_history
            (source_message_id, projection_fingerprint, payload)
         VALUES (?1, ?2, ?3)",
        params![current.source_message_id, current.fingerprint, payload],
    )
    .map_err(|error| sqlite_error(path, "save context_snapshot_history", error))?;
    Ok(())
}

/// Drop the oldest archived projections beyond the rewind ring.
fn prune_context_snapshot_history(conn: &Connection, path: &Path) -> io::Result<()> {
    conn.execute(
        "DELETE FROM context_snapshot_history
         WHERE snapshot_id IN (
            SELECT snapshot_id FROM context_snapshot_history
            ORDER BY source_message_id DESC, snapshot_id DESC
            LIMIT -1 OFFSET ?1
         )",
        [CONTEXT_SNAPSHOT_HISTORY_KEEP as i64],
    )
    .map_err(|error| sqlite_error(path, "prune context_snapshot_history", error))?;
    Ok(())
}

/// One row of a context projection, kept in exactly the strings
/// `context_messages` stores so promotion never re-encodes message JSON.
#[derive(serde::Deserialize, serde::Serialize)]
struct ArchivedContextMessage {
    position: i64,
    role: String,
    content: String,
    tool_calls: Option<String>,
    tool_call_id: Option<String>,
    reasoning_content: Option<String>,
}

/// Read the current projection in the form archived into a ring entry.
fn read_archived_context_messages(
    conn: &Connection,
    path: &Path,
) -> io::Result<Vec<ArchivedContextMessage>> {
    let mut stmt = conn
        .prepare(
            "SELECT position, role, content, tool_calls, tool_call_id, reasoning_content
             FROM context_messages ORDER BY position ASC",
        )
        .map_err(|error| sqlite_error(path, "read context_messages for archive", error))?;
    let rows = stmt
        .query_map([], |row| {
            Ok(ArchivedContextMessage {
                position: row.get(0)?,
                role: row.get(1)?,
                content: row.get(2)?,
                tool_calls: row.get(3)?,
                tool_call_id: row.get(4)?,
                reasoning_content: row.get(5)?,
            })
        })
        .map_err(|error| sqlite_error(path, "read context_messages for archive", error))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| sqlite_error(path, "read context_messages for archive", error))
}

/// Serialize one ring entry into a single gzip payload.
///
/// Compress repeated JSON structure within each projection. Rewinds read an
/// entire entry, so one compressed payload fits that access pattern.
fn encode_context_history_payload(messages: &[ArchivedContextMessage]) -> io::Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    // Stream serialization straight into the gzip encoder instead of
    // materializing the full uncompressed JSON first; `to_writer` emits
    // byte-identical JSON to `to_vec` for the same value.
    serde_json::to_writer(&mut encoder, messages).map_err(io::Error::other)?;
    encoder.finish()
}

fn decode_context_history_payload(payload: &[u8]) -> io::Result<Vec<ArchivedContextMessage>> {
    let mut json = Vec::new();
    GzDecoder::new(payload).read_to_end(&mut json)?;
    serde_json::from_slice(&json).map_err(io::Error::other)
}

/// Restore the newest archived projection whose whole source range survives a
/// truncation that keeps rows up to `max_kept_id`.
///
/// Archived projections that cover removed rows can never serve a later rewind
/// and are dropped. The promoted row itself stays in the ring: it still covers
/// only surviving rows and remains eligible for later cutoffs that cover it. Returns whether a
/// projection was restored.
pub(super) fn promote_context_snapshot_from_history(
    conn: &Connection,
    max_kept_id: i64,
    generation: i64,
) -> io::Result<bool> {
    let entry = conn
        .query_row(
            "SELECT snapshot_id, payload FROM context_snapshot_history
             WHERE source_message_id <= ?1 AND payload IS NOT NULL
             ORDER BY source_message_id DESC LIMIT 1",
            [max_kept_id],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?)),
        )
        .optional()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let Some((snapshot_id, payload)) = entry else {
        return Ok(false);
    };
    let messages = decode_context_history_payload(&payload)?;
    conn.execute("DELETE FROM context_messages", [])
        .map_err(|error| io::Error::other(error.to_string()))?;
    {
        let mut stmt = conn
            .prepare(
                "INSERT INTO context_messages
                    (position, role, content, tool_calls, tool_call_id, reasoning_content)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
        for message in &messages {
            stmt.execute(params![
                message.position,
                message.role,
                message.content,
                message.tool_calls,
                message.tool_call_id,
                message.reasoning_content,
            ])
            .map_err(|error| io::Error::other(error.to_string()))?;
        }
    }
    conn.execute(
        "INSERT INTO context_snapshot
            (singleton, source_message_id, source_generation, projection_fingerprint, compression_state)
         SELECT 1, source_message_id, ?2, projection_fingerprint, NULL
         FROM context_snapshot_history WHERE snapshot_id = ?1
         ON CONFLICT(singleton) DO UPDATE SET
            source_message_id = excluded.source_message_id,
            source_generation = excluded.source_generation,
            projection_fingerprint = excluded.projection_fingerprint,
            compression_state = NULL",
        params![snapshot_id, generation],
    )
    .map_err(|error| io::Error::other(error.to_string()))?;
    conn.execute(
        "DELETE FROM context_snapshot_history WHERE source_message_id > ?1",
        [max_kept_id],
    )
    .map_err(|error| io::Error::other(error.to_string()))?;
    Ok(true)
}

/// Serialize the filtered projection before entering the write critical section.
/// Returns whether guidance filtering preserved every input message.
fn prepare_context_messages(
    messages: &[Message],
) -> io::Result<(Vec<ArchivedContextMessage>, bool)> {
    let mut guidance = ToolGuidanceFilter::new(messages);
    let mut prepared = Vec::with_capacity(messages.len());
    for (position, message) in messages
        .iter()
        .filter(|message| guidance.keep(message))
        .enumerate()
    {
        let content = serde_json::to_string(&message.content)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let tool_calls = message
            .tool_calls
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|error| io::Error::other(error.to_string()))?;
        prepared.push(ArchivedContextMessage {
            position: position as i64,
            role: message.role.clone(),
            content,
            tool_calls,
            tool_call_id: message.tool_call_id.clone(),
            reasoning_content: message.reasoning_content.clone(),
        });
    }
    let guidance_unchanged = prepared.len() == messages.len();
    Ok((prepared, guidance_unchanged))
}

fn insert_context_messages(
    conn: &Connection,
    path: &Path,
    messages: &[ArchivedContextMessage],
) -> io::Result<()> {
    let mut stmt = conn
        .prepare(
            "INSERT INTO context_messages
                (position, role, content, tool_calls, tool_call_id, reasoning_content)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .map_err(|error| sqlite_error(path, "prepare context_messages insert", error))?;
    for message in messages {
        stmt.execute(params![
            message.position,
            message.role,
            message.content,
            message.tool_calls,
            message.tool_call_id,
            message.reasoning_content,
        ])
        .map_err(|error| {
            sqlite_error(
                path,
                &format!("insert context_messages row {}", message.position),
                error,
            )
        })?;
    }
    Ok(())
}
#[cfg(test)]
mod snapshot_preparation_tests {
    use super::super::{append_history_sqlite, truncate_messages_sqlite};
    use super::*;

    const FINGERPRINT: &str = "snapshot-preparation";

    fn message(text: &str) -> Message {
        Message {
            role: "assistant".into(),
            content: serde_json::json!(text),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    struct Fixture {
        dir: std::path::PathBuf,
        path: std::path::PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let dir =
                std::env::temp_dir().join(format!("snapshot-preparation-{}", uuid::Uuid::new_v4()));
            let path = dir.join("history.db");
            let messages = (0..12)
                .flat_map(|turn| {
                    let mut user = message(&format!("question {turn}"));
                    user.role = "user".into();
                    [user, message(&format!("answer {turn}"))]
                })
                .collect();
            append_history_sqlite(&path, messages).unwrap();
            Self { dir, path }
        }

        fn history(&self) -> ContextHistory {
            let mut conn = Connection::open(&self.path).unwrap();
            read_context_history_on_conn(&mut conn, FINGERPRINT).unwrap()
        }

        fn write(&self, text: &str, source: i64) -> SnapshotStamp {
            write_context_snapshot_sqlite_with_revision(
                &self.path,
                &[message(text)],
                source,
                self.history().canonical_generation,
                FINGERPRINT,
                None,
                None,
                Duration::from_secs(5),
            )
            .unwrap()
            .unwrap()
        }

        fn ring_watermarks(&self) -> Vec<i64> {
            let conn = Connection::open(&self.path).unwrap();
            let mut stmt = conn
                .prepare(
                    "SELECT source_message_id FROM context_snapshot_history
                     ORDER BY source_message_id",
                )
                .unwrap();
            stmt.query_map([], |row| row.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            super::super::connection::close_cached_write_conn(&self.path);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn with_preparation_hook<T>(probe: fn(&Path), operation: impl FnOnce() -> T) -> T {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                SNAPSHOT_PREPARATION_HOOK.with(|hook| hook.set(None));
            }
        }
        SNAPSHOT_PREPARATION_HOOK.with(|hook| {
            assert!(hook.replace(Some(probe)).is_none());
        });
        let _reset = Reset;
        let result = operation();
        SNAPSHOT_PREPARATION_HOOK.with(|hook| assert!(hook.get().is_none()));
        result
    }

    fn probe_unlocked_preparation(path: &Path) {
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            // The preparing thread waits for this probe, so acquisition proves
            // it owns neither lock. The deadline bounds a broken implementation
            // without making elapsed time a test assertion.
            with_session_state_lock_until(&path, Instant::now() + Duration::from_secs(5), || {
                let mut conn = Connection::open(&path).unwrap();
                let tx = conn
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .unwrap();
                assert_eq!(read_archived_context_messages(&tx, &path).unwrap().len(), 1);
                tx.commit().unwrap();
                Ok(())
            })
            .unwrap();
        })
        .join()
        .unwrap();
    }

    #[test]
    fn context_snapshot_preparation_releases_lock_before_gzip_and_rows() {
        let fixture = Fixture::new();
        fixture.write("old ☃", 2);
        let stamp = with_preparation_hook(probe_unlocked_preparation, || fixture.write("new ☃", 4));
        assert_eq!(stamp.snapshot_revision, 2);
        assert_eq!(fixture.ring_watermarks(), vec![2]);
        assert_eq!(fixture.history().messages[0].content, "new ☃");
    }

    fn competing_snapshot_write(path: &Path) {
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            assert!(
                write_context_snapshot_sqlite_with_busy_timeout(
                    &path,
                    &[message("competing")],
                    4,
                    0,
                    FINGERPRINT,
                    Duration::from_secs(5),
                )
                .unwrap()
            );
        })
        .join()
        .unwrap();
    }

    #[test]
    fn context_snapshot_preparation_preserves_cas_and_retries_unconditional_races() {
        for conditional in [false, true] {
            let fixture = Fixture::new();
            let original = fixture.write("original", 2);
            let expected = conditional.then_some(original.snapshot_revision);
            let raced = with_preparation_hook(competing_snapshot_write, || {
                write_context_snapshot_sqlite_with_revision(
                    &fixture.path,
                    &[message("prepared")],
                    6,
                    original.canonical_generation,
                    FINGERPRINT,
                    expected,
                    None,
                    Duration::from_secs(5),
                )
                .unwrap()
            });
            if conditional {
                assert!(raced.is_none());
            } else {
                let accepted = raced.expect("a valid unconditional writer recaptures its fallback");
                assert_eq!(accepted.canonical_generation, original.canonical_generation);
                assert_eq!(accepted.snapshot_revision, original.snapshot_revision + 2);
            }
            let current = fixture.history();
            assert_eq!(current.canonical_generation, original.canonical_generation);
            assert_eq!(
                current.snapshot_revision,
                original.snapshot_revision + if conditional { 1 } else { 2 }
            );
            assert_eq!(
                current.messages[0].content,
                if conditional { "competing" } else { "prepared" }
            );
            assert_eq!(
                fixture.ring_watermarks(),
                if conditional { vec![2] } else { vec![2, 4] }
            );
            assert!(
                !write_context_snapshot_sqlite_if_revision(
                    &fixture.path,
                    &[message("still stale")],
                    6,
                    original.canonical_generation,
                    FINGERPRINT,
                    original.snapshot_revision,
                    Duration::from_secs(5),
                )
                .unwrap()
            );
            let retried = fixture.write("retried", 6);
            assert_eq!(retried.snapshot_revision, current.snapshot_revision + 1);
            assert_eq!(
                fixture.ring_watermarks(),
                if conditional {
                    vec![2, 4]
                } else {
                    vec![2, 4, 6]
                }
            );
            assert_eq!(fixture.history().messages[0].content, "retried");
        }
    }

    fn competing_canonical_append(path: &Path) {
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            with_session_state_lock_until(
                &path,
                Instant::now() + Duration::from_secs(5),
                || Ok(()),
            )
            .unwrap();
            append_history_sqlite(&path, vec![message("appended tail")]).unwrap();
        })
        .join()
        .unwrap();
    }

    #[test]
    fn context_snapshot_preparation_allows_canonical_append_and_merges_tail() {
        let fixture = Fixture::new();
        let original = fixture.write("original", 2);
        let written = with_preparation_hook(competing_canonical_append, || {
            write_context_snapshot_sqlite_with_revision(
                &fixture.path,
                &[message("prepared")],
                24,
                original.canonical_generation,
                FINGERPRINT,
                Some(original.snapshot_revision),
                None,
                Duration::from_secs(5),
            )
            .unwrap()
            .unwrap()
        });
        assert_eq!(written.snapshot_revision, original.snapshot_revision + 1);
        let after = fixture.history();
        assert_eq!(after.canonical_generation, original.canonical_generation);
        assert_eq!(after.source_message_id, 25);
        assert_eq!(
            after.messages,
            vec![message("prepared"), message("appended tail")]
        );
        assert!(!after.snapshot_is_current);
        assert_eq!(fixture.ring_watermarks(), vec![2]);
    }

    fn rewind_to_two(path: &Path) {
        competing_rewind(path, 2);
    }

    fn rewind_to_four(path: &Path) {
        competing_rewind(path, 4);
    }

    fn competing_rewind(path: &Path, keep: usize) {
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            with_session_state_lock_until(
                &path,
                Instant::now() + Duration::from_secs(5),
                || Ok(()),
            )
            .unwrap();
            truncate_messages_sqlite(&path, keep).unwrap();
        })
        .join()
        .unwrap();
    }

    #[test]
    fn context_snapshot_preparation_rejects_rewind_and_preserves_fallback() {
        for (probe, retained) in [
            (rewind_to_two as fn(&Path), "older"),
            (rewind_to_four as fn(&Path), "current"),
        ] {
            let fixture = Fixture::new();
            fixture.write("older", 2);
            let before = fixture.write("current", 4);
            let raced = with_preparation_hook(probe, || {
                write_context_snapshot_sqlite_with_revision(
                    &fixture.path,
                    &[message("removed work")],
                    6,
                    before.canonical_generation,
                    FINGERPRINT,
                    Some(before.snapshot_revision),
                    None,
                    Duration::from_secs(5),
                )
                .unwrap()
            });
            assert!(raced.is_none());
            let after = fixture.history();
            assert!(after.canonical_generation > before.canonical_generation);
            assert!(after.snapshot_is_current);
            assert_eq!(after.messages.len(), 1);
            assert_eq!(after.messages[0].content, retained);
            assert_eq!(fixture.ring_watermarks(), vec![2]);
        }
    }

    fn competing_ring_write(path: &Path) {
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            let payload = encode_context_history_payload(&[]).unwrap();
            with_session_state_lock_until(&path, Instant::now() + Duration::from_secs(5), || {
                let conn = Connection::open(&path).unwrap();
                conn.execute(
                    "INSERT INTO context_snapshot_history
                        (source_message_id, projection_fingerprint, payload)
                     VALUES (1, ?1, ?2)",
                    params![FINGERPRINT, payload],
                )
                .unwrap();
                Ok(())
            })
            .unwrap();
        })
        .join()
        .unwrap();
    }

    #[test]
    fn context_snapshot_preparation_revalidates_ring_metadata() {
        let fixture = Fixture::new();
        let original = fixture.write("original", 2);
        let raced = with_preparation_hook(competing_ring_write, || {
            write_context_snapshot_sqlite_with_revision(
                &fixture.path,
                &[message("prepared")],
                4,
                original.canonical_generation,
                FINGERPRINT,
                Some(original.snapshot_revision),
                None,
                Duration::from_secs(5),
            )
            .unwrap()
        });
        let accepted = raced.expect("a ring change does not invalidate the caller's revision");
        assert_eq!(accepted.canonical_generation, original.canonical_generation);
        assert_eq!(accepted.snapshot_revision, original.snapshot_revision + 1);
        assert_eq!(
            fixture.history().snapshot_revision,
            original.snapshot_revision + 1
        );
        assert_eq!(fixture.history().messages[0].content, "prepared");
        assert_eq!(fixture.ring_watermarks(), vec![1, 2]);
        fixture.write("retried", 4);
        assert_eq!(fixture.ring_watermarks(), vec![1, 2, 4]);
    }

    #[test]
    fn context_snapshot_preparation_gzip_preserves_rows_and_bounded_ring() {
        let fixture = Fixture::new();
        fixture.write("older ☃", 2);
        let conn = Connection::open(&fixture.path).unwrap();
        conn.execute(
            "UPDATE context_messages
             SET content = ?1, tool_calls = ?2, tool_call_id = ?3, reasoning_content = ?4",
            params!["  \"older ☃\"  ", " [] ", "call-old", "reasoning ☃"],
        )
        .unwrap();
        let original = read_archived_context_messages(&conn, &fixture.path).unwrap();
        drop(conn);
        fixture.write("newer", 4);
        let conn = Connection::open(&fixture.path).unwrap();
        let payload: Vec<u8> = conn
            .query_row(
                "SELECT payload FROM context_snapshot_history WHERE source_message_id = 2",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let restored = decode_context_history_payload(&payload).unwrap();
        assert_eq!(
            serde_json::to_value(&restored).unwrap(),
            serde_json::to_value(&original).unwrap()
        );
        drop(conn);
        for source in (6..=24).step_by(2) {
            fixture.write(&format!("snapshot {source}"), source);
        }
        assert_eq!(
            fixture.ring_watermarks(),
            vec![8, 10, 12, 14, 16, 18, 20, 22]
        );
        fixture.write("same watermark", 24);
        let archived_once = fixture.ring_watermarks();
        fixture.write("same watermark again", 24);
        assert_eq!(fixture.ring_watermarks(), archived_once);
        assert_eq!(archived_once.len(), CONTEXT_SNAPSHOT_HISTORY_KEEP);
        truncate_messages_sqlite(&fixture.path, 22).unwrap();
        let promoted = fixture.history();
        assert!(promoted.snapshot_is_current);
        assert_eq!(promoted.messages[0].content, "snapshot 22");
    }
}

pub(in crate::ai) fn build_message_arr_sqlite(
    history_count: usize,
    history_file: &Path,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let conn = match open_history_db(history_file) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err.into()),
    };
    init_history_schema(&conn)?;

    let Some(limit) = i64::try_from(history_count).ok() else {
        return Ok(read_messages_with_sql(
            &conn,
            "SELECT role, content, tool_calls, tool_call_id, reasoning_content
             FROM messages
             ORDER BY id ASC",
        )?);
    };
    let mut messages = read_messages_with_sql_params(
        &conn,
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content
         FROM messages
         ORDER BY id DESC
         LIMIT ?1",
        params![limit],
    )?;
    messages.reverse();
    Ok(messages)
}

pub(in crate::ai) fn read_recent_messages_sqlite(
    history_file: &Path,
    limit: usize,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    if limit == 0 {
        return Ok(Vec::new());
    }

    let conn = match open_history_db(history_file) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err.into()),
    };
    init_history_schema(&conn)?;

    let mut stmt = conn.prepare(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content
         FROM messages
         ORDER BY id DESC
         LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![limit as i64], |row| {
        let role: String = row.get(0)?;
        let content: String = row.get(1)?;
        let tool_calls: Option<String> = row.get(2)?;
        let tool_call_id: Option<String> = row.get(3)?;
        let reasoning_content: Option<String> = row.get(4)?;
        Ok(Message {
            role,
            content: decode_message_content(&content),
            tool_calls: decode_tool_calls(tool_calls.as_deref()),
            tool_call_id,
            reasoning_content,
        })
    })?;

    let mut messages = Vec::new();
    for row in rows {
        messages.push(row?);
    }
    Ok(messages)
}

pub(in crate::ai) fn read_recent_turn_window_sqlite(
    history_file: &Path,
    keep_last_user_turns: usize,
) -> Result<RecentTurnWindow, Box<dyn std::error::Error>> {
    let conn = match open_history_db(history_file) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Ok(RecentTurnWindow {
                messages: Vec::new(),
                start_message_id: None,
                has_older_messages: false,
            });
        }
        Err(err) => return Err(err.into()),
    };
    init_history_schema(&conn)?;

    if keep_last_user_turns == 0 {
        let messages = read_messages_with_sql(
            &conn,
            "SELECT role, content, tool_calls, tool_call_id, reasoning_content
             FROM messages
             ORDER BY id ASC",
        )?;
        return Ok(RecentTurnWindow {
            messages,
            start_message_id: None,
            has_older_messages: false,
        });
    }

    let threshold_user_id: Option<i64> = conn
        .query_row(
            "SELECT id FROM messages
             WHERE role='user'
             ORDER BY id DESC
             LIMIT 1 OFFSET ?1",
            params![keep_last_user_turns.saturating_sub(1) as i64],
            |row| row.get(0),
        )
        .optional()?;

    let Some(start_message_id) = threshold_user_id else {
        let messages = read_messages_with_sql(
            &conn,
            "SELECT role, content, tool_calls, tool_call_id, reasoning_content
             FROM messages
             ORDER BY id ASC",
        )?;
        return Ok(RecentTurnWindow {
            messages,
            start_message_id: None,
            has_older_messages: false,
        });
    };

    let has_older_messages = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM messages WHERE id < ?1 LIMIT 1)",
            params![start_message_id],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        != 0;

    let messages = read_messages_since_id(&conn, start_message_id)?;
    Ok(RecentTurnWindow {
        messages,
        start_message_id: Some(start_message_id),
        has_older_messages,
    })
}
