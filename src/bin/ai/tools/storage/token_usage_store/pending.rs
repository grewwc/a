use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use aios_kernel::primitives::{
    LlmReportedTokens, LlmUsageAttribution, LlmUsageReceipt, LlmUsageRecord,
};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params, types::Type};
use serde::{Deserialize, Serialize};

use crate::ai::driver::session_pid::process_start_token;
use crate::ai::tools::task_tools::BackendId;

use super::{SQLITE_BUSY_TIMEOUT, lock_connection, process_alive, retention_secs};

#[derive(Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Owner {
    pid: u32,
    started: Option<String>,
}

impl Owner {
    fn current() -> Self {
        Self {
            pid: std::process::id(),
            started: Self::own_start_token().cloned(),
        }
    }

    fn own_start_token() -> Option<&'static String> {
        static START: OnceLock<Option<String>> = OnceLock::new();
        START
            .get_or_init(|| process_start_token(std::process::id() as i32, Some("UTC0")))
            .as_ref()
    }

    pub(super) fn exited(&self) -> bool {
        let Ok(pid) = i32::try_from(self.pid) else {
            return false;
        };
        if pid <= 0 {
            return false;
        }
        if self.pid == std::process::id() {
            return self
                .started
                .as_ref()
                .zip(Self::own_start_token())
                .is_some_and(|(recorded, current)| recorded != current);
        }
        if !process_alive(self.pid) {
            return true;
        }
        // An unavailable start time is inconclusive. A different start time
        // proves that this PID now belongs to a different process.
        let current = process_start_token(pid, Some("UTC0"));
        self.started
            .as_ref()
            .zip(current.as_ref())
            .is_some_and(|(recorded, current)| recorded != current)
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Snapshot {
    pub(super) owner: Owner,
    pub(super) updated_at: i64,
    pub(super) backend: String,
    pub(super) thread_id: String,
    pub(super) turn_id: String,
    model: String,
    input_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
    total_tokens: u64,
    cached_input_tokens: u64,
    unreported_token_fields: u8,
}

impl Snapshot {
    pub(super) fn new(
        receipt: &LlmUsageReceipt,
        model: &str,
        tokens: LlmReportedTokens,
        updated_at: i64,
    ) -> Self {
        let input = tokens.prompt_tokens.unwrap_or_default();
        let output = tokens.completion_tokens.unwrap_or_default();
        let reasoning = tokens.reasoning_tokens.unwrap_or_default();
        Self {
            owner: Owner::current(),
            updated_at,
            backend: receipt.backend.to_owned(),
            thread_id: receipt.thread_id.clone(),
            turn_id: receipt.turn_id.clone(),
            model: model.to_owned(),
            input_tokens: input,
            output_tokens: output,
            reasoning_tokens: tokens
                .completion_tokens
                .map_or(reasoning, |n| reasoning.min(n)),
            total_tokens: input.saturating_add(output),
            cached_input_tokens: tokens.cached_prompt_tokens.unwrap_or_default(),
            unreported_token_fields: tokens.unreported_fields(),
        }
    }

    pub(super) fn recovered_record(&self) -> Option<LlmUsageRecord> {
        let backend = BackendId::canonical_stored(Some(&self.backend))?;
        let adapter = backend.resolve();
        if !adapter.descriptor().supports_proxy {
            return None;
        }
        Some(LlmUsageRecord {
            seq: 0,
            tick: 0,
            pid: 0,
            model: self.model.clone(),
            prompt_tokens: self.input_tokens,
            completion_tokens: self.output_tokens,
            reasoning_tokens: self.reasoning_tokens,
            total_tokens: self.total_tokens,
            cached_prompt_tokens: self.cached_input_tokens,
            latency_ms: 0,
            cost_micros: 0,
            unreported_token_fields: self.unreported_token_fields,
            attribution: LlmUsageAttribution {
                source: Some(adapter.proxy_usage_source()),
                receipt: Some(LlmUsageReceipt {
                    backend: backend.as_str(),
                    thread_id: self.thread_id.clone(),
                    turn_id: self.turn_id.clone(),
                }),
            },
        })
    }
}

pub(super) struct PendingStore {
    path: Option<PathBuf>,
    writer: Mutex<Option<Connection>>,
}

impl PendingStore {
    pub(super) fn new(database_path: Option<&Path>) -> Self {
        Self {
            path: database_path.map(|path| {
                let mut name = path.as_os_str().to_owned();
                name.push(".pending");
                PathBuf::from(name)
            }),
            writer: Mutex::new(None),
        }
    }

    fn open(path: &Path, flags: OpenFlags, timeout: Duration) -> rusqlite::Result<Connection> {
        let conn = Connection::open_with_flags(path, flags | OpenFlags::SQLITE_OPEN_NOFOLLOW)?;
        conn.busy_timeout(timeout)?;
        Ok(conn)
    }

    fn open_writer(&self) -> Result<Connection, String> {
        let conn = if let Some(path) = &self.path {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            Self::open(
                path,
                OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
                SQLITE_BUSY_TIMEOUT,
            )
            .map_err(|e| e.to_string())?
        } else {
            Connection::open_in_memory().map_err(|e| e.to_string())?
        };
        conn.query_row("PRAGMA journal_mode = WAL", [], |_| Ok(()))
            .map_err(|e| e.to_string())?;
        conn.pragma_update(None, "synchronous", "FULL")
            .map_err(|e| e.to_string())?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS pending_proxy_usage (
                backend TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (backend, thread_id, turn_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS pending_proxy_usage_updated_at ON pending_proxy_usage(updated_at);",
        ).map_err(|e| e.to_string())?;
        Ok(conn)
    }

    pub(super) fn publish(&self, snapshot: &Snapshot) -> Result<(), String> {
        let payload = serde_json::to_string(snapshot).map_err(|e| e.to_string())?;
        let mut writer = lock_connection(&self.writer);
        if writer.is_none() {
            *writer = Some(self.open_writer()?);
        }
        let conn = writer.as_mut().expect("initialized pending usage store");
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        // Completing a turn can republish the last cumulative report. Keep
        // the observation time when the report and its owner are identical.
        tx.execute(
            "INSERT INTO pending_proxy_usage (backend, thread_id, turn_id, updated_at, payload)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(backend, thread_id, turn_id) DO UPDATE SET
                updated_at = excluded.updated_at, payload = excluded.payload
             WHERE json_remove(pending_proxy_usage.payload, '$.updated_at')
                != json_remove(excluded.payload, '$.updated_at')",
            params![
                snapshot.backend,
                snapshot.thread_id,
                snapshot.turn_id,
                snapshot.updated_at,
                payload
            ],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "DELETE FROM pending_proxy_usage WHERE updated_at < ?1",
            [snapshot.updated_at.saturating_sub(retention_secs())],
        )
        .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())
    }

    pub(super) fn read(&self, cutoff: i64) -> Result<Vec<Snapshot>, String> {
        self.read_with(|conn| Self::read_on(conn, cutoff))
    }

    pub(super) fn timestamp(&self, receipt: &LlmUsageReceipt) -> Result<Option<i64>, String> {
        self.read_with(|conn| {
            conn.query_row(
                "SELECT updated_at FROM pending_proxy_usage
                 WHERE backend = ?1 AND thread_id = ?2 AND turn_id = ?3",
                params![receipt.backend, receipt.thread_id, receipt.turn_id],
                |row| row.get(0),
            )
            .optional()
        })
    }

    fn read_with<T: Default>(
        &self,
        query: impl FnOnce(&Connection) -> rusqlite::Result<T>,
    ) -> Result<T, String> {
        if let Some(path) = &self.path {
            if !path.try_exists().map_err(|e| e.to_string())? {
                return Ok(T::default());
            }
            let conn = Self::open(path, OpenFlags::SQLITE_OPEN_READ_ONLY, SQLITE_BUSY_TIMEOUT)
                .map_err(|e| e.to_string())?;
            let tx = conn.unchecked_transaction().map_err(|e| e.to_string())?;
            // A fresh publisher may have created the file without committing the table yet.
            if !tx
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name = 'pending_proxy_usage')",
                    [],
                    |row| row.get::<_, bool>(0),
                )
                .map_err(|e| e.to_string())?
            {
                return Ok(T::default());
            }
            query(&tx).map_err(|e| e.to_string())
        } else {
            let writer = lock_connection(&self.writer);
            writer
                .as_ref()
                .map_or_else(|| Ok(T::default()), query)
                .map_err(|e| e.to_string())
        }
    }

    pub(super) fn read_on(conn: &Connection, cutoff: i64) -> rusqlite::Result<Vec<Snapshot>> {
        let mut stmt = conn.prepare_cached(
            "SELECT payload FROM pending_proxy_usage WHERE updated_at BETWEEN ?1 AND unixepoch()",
        )?;
        stmt.query_map([cutoff], |row| {
            let payload: String = row.get(0)?;
            serde_json::from_str(&payload).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(0, Type::Text, Box::new(error))
            })
        })?
        .collect()
    }

    pub(super) fn open_recovery(&self) -> rusqlite::Result<Connection> {
        let path = self
            .path
            .as_ref()
            .expect("only on-disk usage can need recovery");
        Self::open(path, OpenFlags::SQLITE_OPEN_READ_WRITE, Duration::ZERO)
    }

    pub(super) fn remove_settled(&self, records: &[LlmUsageRecord]) -> Result<(), String> {
        let receipts: Vec<_> = records
            .iter()
            .filter_map(|record| record.attribution.receipt.as_ref())
            .collect();
        if receipts.is_empty() {
            return Ok(());
        }
        let mut writer = lock_connection(&self.writer);
        if writer.is_none() {
            let Some(path) = &self.path else {
                return Ok(());
            };
            if !path.try_exists().map_err(|e| e.to_string())? {
                return Ok(());
            }
            *writer = Some(self.open_writer()?);
        }
        let conn = writer.as_mut().expect("initialized pending usage store");
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        Self::delete_on(&tx, receipts).map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())
    }

    pub(super) fn delete_on<'a>(
        conn: &Connection,
        receipts: impl IntoIterator<Item = &'a LlmUsageReceipt>,
    ) -> rusqlite::Result<()> {
        let mut stmt = conn.prepare_cached(
            "DELETE FROM pending_proxy_usage WHERE backend = ?1 AND thread_id = ?2 AND turn_id = ?3",
        )?;
        for receipt in receipts {
            stmt.execute(params![receipt.backend, receipt.thread_id, receipt.turn_id])?;
        }
        Ok(())
    }
}
