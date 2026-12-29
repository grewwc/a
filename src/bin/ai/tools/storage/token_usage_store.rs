//! LLM token usage stats storage (separate SQLite table), with cost and per-day trends.
//!
//! The "collection" side of auditing is handled by the OS layer: the kernel's `LlmOps::llm_account`
//! appends usage to a bounded ledger at the end of every LLM call (see
//! `aios_kernel::primitives::LlmUsageRing`). This module is the "persistence" side of auditing:
//! it drains [`LlmUsageRecord`] entries from the kernel ledger into a separate `token_usage`
//! table, recording:
//!   - `created_at`     : proxy snapshot time or batch persistence time (Unix epoch seconds)
//!   - `model`          : model name
//!   - `source`         : main, subagent, or proxy origin
//!   - `input_tokens`   : input tokens (prompt_tokens)
//!   - `output_tokens`  : output tokens (completion_tokens)
//!   - `total_tokens`   : total tokens (prompt + completion)
//!   - `unreported_token_fields` : bitmask of missing token counts
//!
//! A row records one usage report. External backends that aggregate usage
//! per turn contribute one row per reported turn.
//!
//! The database defaults to `~/.config/rust_tools/token_usage.db`, in the same directory as
//! `agent_memory.db`. The connection lives in a global mutex to avoid
//! contending with the `app.os` kernel lock. Ordinary failed writes remain
//! eligible for best-effort retry; stable receipted writes retain strict
//! exactly-once settlement semantics.
//!
//! Proxy usage reports are cumulative snapshots in `<usage db>.pending`. This
//! database has its own writer lock. Aggregates capture pending rows first,
//! then use receipts from the same SQLite snapshot as the settled rows to mask
//! pending copies before physical cleanup. A later reader can settle the last
//! observed report when the publishing PID and start time prove the owner has
//! exited. Pending reports expire under the usage retention setting.
//!
//! Follows the repo convention: no migrations framework; tables are created with `CREATE TABLE IF NOT EXISTS`.
//! Supports purging data older than the retention window (`cleanup_old_locked`), auto-triggered periodically from the write path. New
//! columns are migrated incrementally via `ALTER TABLE ADD COLUMN`, ignoring "duplicate column" errors.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, TransactionBehavior, params};

use aios_kernel::primitives::{LlmReportedTokens, LlmUsageReceipt, LlmUsageRecord};

use crate::ai::{config_schema::AiConfig, unix_secs};
use crate::commonw::{FastSet, configw};

mod pending;

use pending::{PendingStore, Snapshot};

/// Default retention days: records older than this are deleted during automatic cleanup.
const DEFAULT_RETAIN_DAYS: u64 = 90;
/// Number of writes that trigger one automatic cleanup pass (avoids a full-table scan on every write).
const CLEANUP_EVERY_N_INSERTS: u64 = 100;

/// Self-insertion counter used to trigger automatic cleanup at a fixed frequency.
static INSERT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Kernel ledger cursor (`LlmUsageRecord::seq`) for records already handled.
/// Advances after a successful persist or an empty drain.
static DRAIN_CURSOR: AtomicU64 = AtomicU64::new(0);

struct UsageStore {
    path: Option<PathBuf>,
    writer: Mutex<Option<Connection>>,
    pending: PendingStore,
}

impl UsageStore {
    fn new(path: Option<PathBuf>) -> Self {
        Self {
            pending: PendingStore::new(path.as_deref()),
            path,
            writer: Mutex::new(None),
        }
    }
}

static STORE: LazyLock<UsageStore> = LazyLock::new(|| {
    #[cfg(test)]
    let path = std::env::var_os(TEST_DB_ENV).map(PathBuf::from);
    #[cfg(not(test))]
    let path = Some(store_path());
    UsageStore::new(path)
});

#[cfg(test)]
pub(crate) const TEST_DB_ENV: &str = "A_TEST_TOKEN_USAGE_DB";

fn lock_connection(store: &Mutex<Option<Connection>>) -> MutexGuard<'_, Option<Connection>> {
    store
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn store_connection<'a>(
    conn: &'a mut Option<Connection>,
    path: Option<&Path>,
) -> Result<&'a mut Connection, String> {
    if conn.is_none() {
        *conn = Some(open_store(path)?);
    }
    Ok(conn.as_mut().expect("initialized usage store"))
}

pub(crate) const SERVE_DB_ENV: &str = "A_SERVE_TOKEN_USAGE_DB";
static SERVE_DB_PATH: OnceLock<PathBuf> = OnceLock::new();

pub(crate) fn set_serve_db_path(path: PathBuf) {
    if path.is_absolute() {
        let _ = SERVE_DB_PATH.set(path);
    }
}

/// Resolve the database file path: prefer the `ai.token_usage.db` config key, else the default path.
fn db_path() -> PathBuf {
    if let Some(path) = SERVE_DB_PATH.get() {
        return path.clone();
    }
    let cfg = configw::get_all_config();
    let raw = cfg
        .get_opt(AiConfig::TOKEN_USAGE_DB)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "~/.config/rust_tools/token_usage.db".to_string());
    let path = PathBuf::from(crate::commonw::utils::expanduser(raw.trim()).as_ref());
    std::fs::canonicalize(&path)
        .or_else(|_| std::path::absolute(&path))
        .unwrap_or(path)
}

/// Open and initialize the database connection.
fn open_store(path: Option<&Path>) -> Result<Connection, String> {
    let conn = if let Some(path) = path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create token_usage db parent dir failed: {e}"))?;
        }
        Connection::open(path)
            .map_err(|e| format!("open token_usage db at {}: {e}", path.display()))?
    } else {
        Connection::open_in_memory().map_err(|e| format!("open in-memory token_usage db: {e}"))?
    };
    conn.busy_timeout(SQLITE_BUSY_TIMEOUT)
        .map_err(|e| e.to_string())?;
    let _ = conn.pragma_update(None, "journal_mode", "WAL");
    // The receipt must be durable before its separate pending row is deleted.
    conn.pragma_update(None, "synchronous", "FULL")
        .map_err(|e| e.to_string())?;
    init_store_schema(&conn).map_err(|e| format!("init token_usage schema: {e}"))?;
    Ok(conn)
}

const SQLITE_BUSY_TIMEOUT: Duration = Duration::from_millis(200);

fn open_usage_reader(path: &Path) -> rusqlite::Result<Connection> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    conn.busy_timeout(SQLITE_BUSY_TIMEOUT)?;
    Ok(conn)
}

impl UsageStore {
    fn read<T>(&self, query: impl FnOnce(&UsageReader<'_>) -> Option<T>) -> Option<T> {
        let now = unix_secs() as i64;
        let cutoff = now.saturating_sub(retention_secs());
        let pending = self
            .pending
            .read(cutoff)
            .inspect_err(|error| eprintln!("[TokenUsage] read pending usage failed: {error}"))
            .ok()?;
        let result = if let Some(path) = &self.path {
            // Capture pending before establishing a SQLite read snapshot. A
            // missing pending row after cleanup implies its receipt is committed.
            let conn = if path.try_exists().ok()? {
                open_usage_reader(path).ok()?
            } else {
                Connection::open_in_memory().ok()?
            };
            let snapshot = conn.unchecked_transaction().ok()?;
            query(&UsageReader::new(&snapshot, &pending, now)?)
        } else {
            let mut writer = lock_connection(&self.writer);
            let conn = store_connection(&mut writer, None).ok()?;
            let snapshot = conn.unchecked_transaction().ok()?;
            query(&UsageReader::new(&snapshot, &pending, now)?)
        };
        if let Some(path) = &self.path
            && result.is_some()
        {
            self.recover_abandoned(path, &pending, cutoff);
        }
        result
    }
}

fn init_store_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        // Create the full schema for new databases; skip when an existing DB already has the table.
        r#"
        CREATE TABLE IF NOT EXISTS token_usage (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at    INTEGER NOT NULL,
            model         TEXT NOT NULL,
            input_tokens  INTEGER NOT NULL,
            output_tokens  INTEGER NOT NULL,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens   INTEGER NOT NULL,
            cost_micros    INTEGER NOT NULL DEFAULT 0,
            cached_input_tokens INTEGER NOT NULL DEFAULT 0,
            unreported_token_fields INTEGER NOT NULL DEFAULT 0,
            source        TEXT NOT NULL DEFAULT 'unknown'
        );
        CREATE INDEX IF NOT EXISTS idx_token_usage_created_at ON token_usage(created_at);
        CREATE TABLE IF NOT EXISTS token_usage_receipts (
            backend   TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            turn_id   TEXT NOT NULL,
            PRIMARY KEY (backend, thread_id, turn_id)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS token_usage_inflight_turns (
            backend              TEXT NOT NULL,
            thread_id            TEXT NOT NULL,
            turn_id              TEXT NOT NULL,
            pid                  INTEGER NOT NULL,
            updated_at           INTEGER NOT NULL,
            model                TEXT NOT NULL,
            input_tokens         INTEGER NOT NULL,
            output_tokens        INTEGER NOT NULL,
            reasoning_tokens     INTEGER NOT NULL,
            total_tokens         INTEGER NOT NULL,
            cached_input_tokens  INTEGER NOT NULL DEFAULT 0,
            unreported_token_fields INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (backend, thread_id, turn_id)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS idx_token_usage_inflight_turns_updated_at
            ON token_usage_inflight_turns(updated_at);
        -- Receipt and settled usage are inserted in one transaction.
        CREATE TRIGGER IF NOT EXISTS clear_inflight_on_receipt AFTER INSERT ON token_usage_receipts
        BEGIN
            DELETE FROM token_usage_inflight_turns
            WHERE backend = NEW.backend AND thread_id = NEW.thread_id AND turn_id = NEW.turn_id;
        END;
        "#,
    )?;
    migrate_token_usage_columns(conn)
}

fn migrate_token_usage_columns(conn: &Connection) -> rusqlite::Result<()> {
    // Incremental migration: add the new columns to existing databases (ignoring "duplicate column" errors).
    let migrations = [
        "ALTER TABLE token_usage ADD COLUMN cost_micros INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN reasoning_tokens INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN cached_input_tokens INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN unreported_token_fields INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN source TEXT NOT NULL DEFAULT 'unknown'",
        "ALTER TABLE token_usage_inflight_turns ADD COLUMN unreported_token_fields INTEGER NOT NULL DEFAULT 0",
    ];
    for sql in &migrations {
        if let Err(e) = conn.execute_batch(sql) {
            let msg = e.to_string();
            if !msg.to_lowercase().contains("duplicate column") {
                return Err(e);
            }
        }
    }
    Ok(())
}

/// Current drain cursor: callers use it to fetch incremental ledger records from the kernel.
pub(crate) fn drain_cursor() -> u64 {
    DRAIN_CURSOR.load(Ordering::Relaxed)
}

/// Serializes the whole "drain from the kernel ledger -> persist -> advance the cursor"
/// sequence performed by `charge_llm_usage_via_kernel`. Without it, two concurrent LLM
/// callers (e.g. in-process subagents) could both read the same cursor, drain the same
/// ledger records, and double-insert them into `token_usage`. The cursor advances
/// before this lock is released, after a commit or an empty drain,
/// so waiting callers fetch only newer records.
pub(crate) fn drain_lock() -> std::sync::MutexGuard<'static, ()> {
    static DRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DRAIN_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Advance past the drained snapshot after committing any records it contains.
pub(crate) fn persist_drained(records: &[LlmUsageRecord], new_head: u64) -> Result<(), String> {
    if !records.is_empty() {
        persist_records(records)?;
    }
    DRAIN_CURSOR.store(new_head, Ordering::Relaxed);
    Ok(())
}

/// A stable receipt and its usage row are committed together before the kernel
/// charges the owner. A concurrent or replayed report therefore returns false.
pub(crate) fn persist_receipted(record: &LlmUsageRecord) -> Result<bool, String> {
    debug_assert!(record.attribution.receipt.is_some());
    persist_records(std::slice::from_ref(record)).map(|inserted| inserted == 1)
}

fn persist_records(records: &[LlmUsageRecord]) -> Result<u64, String> {
    STORE.persist(records)
}

impl UsageStore {
    fn persist(&self, records: &[LlmUsageRecord]) -> Result<u64, String> {
        self.persist_at(records, unix_secs() as i64)
    }

    fn persist_at(&self, records: &[LlmUsageRecord], now: i64) -> Result<u64, String> {
        let inserted = {
            let mut writer = lock_connection(&self.writer);
            let conn = store_connection(&mut writer, self.path.as_deref())?;
            let dated_records = records
                .iter()
                .map(|record| {
                    let timestamp = match &record.attribution.receipt {
                        Some(receipt) => self.pending.timestamp(receipt)?.unwrap_or(now),
                        None => now,
                    };
                    Ok((timestamp, record))
                })
                .collect::<Result<Vec<_>, String>>()?;
            let inserted = insert_records(conn, dated_records).map_err(|e| e.to_string())?;
            cleanup_after_insert(conn, inserted);
            inserted
        };
        // Receipts already hide these rows for readers, even if cleanup fails
        // or a process exits between the two commits.
        if let Err(error) = self.pending.remove_settled(records) {
            eprintln!("[TokenUsage] pending usage cleanup deferred: {error}");
        }
        Ok(inserted)
    }

    fn recover_abandoned(&self, path: &Path, pending: &[Snapshot], cutoff: i64) {
        let mut visited = FastSet::default();
        let exited: FastSet<_> = pending
            .iter()
            .map(|snapshot| &snapshot.owner)
            .filter(|owner| visited.insert(*owner) && owner.exited())
            .collect();
        if exited.is_empty() {
            return;
        }
        if let Err(error) = self.recover_abandoned_on(path, cutoff, &exited) {
            // Polling still returns the pending totals while the writer is busy.
            if !matches!(
                error.sqlite_error_code(),
                Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
            ) {
                eprintln!("[TokenUsage] pending usage recovery deferred: {error}");
            }
        }
    }

    fn recover_abandoned_on(
        &self,
        path: &Path,
        cutoff: i64,
        exited: &FastSet<&pending::Owner>,
    ) -> rusqlite::Result<()> {
        let mut writer = Connection::open(path)?;
        writer.busy_timeout(Duration::ZERO)?;
        let _ = writer.pragma_update(None, "journal_mode", "WAL");
        writer.pragma_update(None, "synchronous", "FULL")?;
        // Only take the sidecar write lock after winning the main write lock.
        // An unrelated main writer therefore cannot delay snapshot publication.
        let settled = writer.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut pending = self.pending.open_recovery()?;
        let pending_tx = pending.transaction_with_behavior(TransactionBehavior::Immediate)?;
        // Read again after proving the owner exited. It may have published a
        // newer cumulative report before exiting.
        let candidates = PendingStore::read_on(&pending_tx, cutoff)?;
        let records: Vec<_> = candidates
            .iter()
            .filter(|snapshot| exited.contains(&snapshot.owner))
            .filter_map(|snapshot| Some((snapshot.updated_at, snapshot.recovered_record()?)))
            .collect();
        if records.is_empty() {
            return Ok(());
        }
        init_store_schema(&settled)?;
        let inserted =
            insert_records_on(&settled, records.iter().map(|(ts, record)| (*ts, record)))?;
        settled.commit()?;
        PendingStore::delete_on(
            &pending_tx,
            records
                .iter()
                .filter_map(|(_, record)| record.attribution.receipt.as_ref()),
        )?;
        pending_tx.commit()?;
        cleanup_after_insert(&mut writer, inserted);
        Ok(())
    }
}

fn insert_records<'a>(
    conn: &mut Connection,
    records: impl IntoIterator<Item = (i64, &'a LlmUsageRecord)>,
) -> rusqlite::Result<u64> {
    let tx = conn.transaction()?;
    let inserted = insert_records_on(&tx, records)?;
    tx.commit()?;
    Ok(inserted)
}

fn insert_records_on<'a>(
    conn: &Connection,
    records: impl IntoIterator<Item = (i64, &'a LlmUsageRecord)>,
) -> rusqlite::Result<u64> {
    // Commit receipts and usage together. Receipts survive usage retention so
    // a resumed backend cannot make an already-counted turn look new again.
    let mut inserted = 0u64;
    let mut receipt_stmt = conn.prepare_cached(
        "INSERT INTO token_usage_receipts (backend, thread_id, turn_id) VALUES (?1, ?2, ?3) \
             ON CONFLICT(backend, thread_id, turn_id) DO NOTHING",
    )?;
    let mut stmt = conn.prepare_cached(
        "INSERT INTO token_usage (created_at, model, input_tokens, output_tokens, \
             reasoning_tokens, total_tokens, cost_micros, cached_input_tokens, \
             unreported_token_fields, source) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
    )?;
    for (ts, r) in records {
        if let Some(receipt) = &r.attribution.receipt
            && receipt_stmt.execute(params![receipt.backend, receipt.thread_id, receipt.turn_id])?
                == 0
        {
            continue;
        }
        stmt.execute(params![
            ts,
            r.model,
            sqlite_count(r.prompt_tokens),
            sqlite_count(r.completion_tokens),
            sqlite_count(r.reasoning_tokens),
            sqlite_count(r.total_tokens),
            sqlite_count(r.cost_micros),
            sqlite_count(r.cached_prompt_tokens),
            r.unreported_token_fields,
            r.attribution.source.unwrap_or("unknown"),
        ])?;
        inserted += 1;
    }
    Ok(inserted)
}

fn sqlite_count(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn retention_secs() -> i64 {
    let days = configw::get_all_config()
        .get_opt(AiConfig::TOKEN_USAGE_RETAIN_DAYS)
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|d| *d > 0)
        .unwrap_or(DEFAULT_RETAIN_DAYS);
    sqlite_count(days.saturating_mul(86_400))
}

fn cleanup_after_insert(conn: &mut Connection, inserted: u64) {
    if inserted == 0 {
        return;
    }
    let n = INSERT_COUNTER.fetch_add(inserted, Ordering::Relaxed) + inserted;
    let periodic = n % CLEANUP_EVERY_N_INSERTS < inserted;
    if n == inserted || periodic {
        prune_inflight(conn);
    }
    if periodic {
        cleanup_old_locked(conn);
    }
}

/// Delete records outside the retention window while holding the connection lock.
fn cleanup_old_locked(conn: &mut Connection) {
    let cutoff = (unix_secs() as i64).saturating_sub(retention_secs());
    if let Err(e) = conn.execute("DELETE FROM token_usage WHERE created_at < ?1", [cutoff]) {
        eprintln!("[TokenUsage] cleanup failed: {e}");
    }
}

/// Aggregated token usage over a time window.
#[derive(Debug, Clone, Default)]
pub(crate) struct UsageTotals {
    pub calls: u64,
    pub input: u64,
    pub output: u64,
    /// The subset of `output` spent on reasoning/thinking.
    pub reasoning: u64,
    pub total: u64,
    pub incomplete: bool,
}

/// One usage row aggregated by a model or source label.
#[derive(Debug, Clone)]
pub(crate) struct GroupedUsage {
    pub label: String,
    pub calls: u64,
    pub input: u64,
    /// The subset of `input` the provider reported as served from its prompt
    /// cache. Rows persisted before this column existed contribute 0, so the
    /// ratio is a lower bound for windows that span the migration.
    pub cached_input: u64,
    pub output: u64,
    /// The subset of `output` spent on reasoning/thinking.
    pub reasoning: u64,
    pub total: u64,
    pub incomplete: bool,
    pub cache_ratio_known: bool,
}

/// One usage row aggregated per day.
#[derive(Debug, Clone)]
pub(crate) struct DailyUsage {
    pub day: String,
    pub calls: u64,
    pub input: u64,
    /// Subset of `input` the provider reported as served from its prompt cache.
    pub cached_input: u64,
    pub output: u64,
    /// The subset of `output` spent on reasoning/thinking.
    pub reasoning: u64,
    pub total: u64,
    pub incomplete: bool,
    /// False when any counted row lacked prompt or cache-reported fields.
    pub cache_ratio_known: bool,
}

struct UsageReader<'a> {
    conn: &'a Connection,
    pending: String,
    legacy_since: i64,
    legacy_pids: String,
    reported_usage: String,
}

fn table_columns(conn: &Connection, table: &str) -> rusqlite::Result<FastSet<String>> {
    let mut stmt = conn.prepare_cached("SELECT name FROM pragma_table_info(?1)")?;
    stmt.query_map([table], |row| row.get(0))?.collect()
}

impl<'a> UsageReader<'a> {
    fn new(conn: &'a Connection, pending: &[Snapshot], now: i64) -> Option<Self> {
        // A reader should work while a new or older database is waiting for
        // schema initialization. Use the same defaults as the writer migration.
        let settled = table_columns(conn, "token_usage").ok()?;
        let legacy = table_columns(conn, "token_usage_inflight_turns").ok()?;
        let has_receipts = !table_columns(conn, "token_usage_receipts").ok()?.is_empty();
        let unreceipted = |alias: &str| {
            if has_receipts {
                format!("AND NOT EXISTS (SELECT 1 FROM token_usage_receipts r WHERE
                      r.backend = {alias}.backend AND r.thread_id = {alias}.thread_id AND r.turn_id = {alias}.turn_id)")
            } else {
                String::new()
            }
        };
        let pending_only = unreceipted("p");
        let mut reported_usage = format!(
            "WITH limits AS (SELECT ?1 AS cutoff, ?2 AS pending, ?3 AS legacy_since, ?4 AS legacy_pids),
             pending AS (
                SELECT value ->> '$.backend' AS backend, value ->> '$.thread_id' AS thread_id,
                       value ->> '$.turn_id' AS turn_id, value ->> '$.model' AS model,
                       value ->> '$.updated_at' AS created_at, value ->> '$.input_tokens' AS input_tokens,
                       value ->> '$.output_tokens' AS output_tokens, value ->> '$.reasoning_tokens' AS reasoning_tokens,
                       value ->> '$.total_tokens' AS total_tokens, value ->> '$.cached_input_tokens' AS cached_input_tokens,
                       value ->> '$.unreported_token_fields' AS unreported_token_fields
                FROM json_each((SELECT pending FROM limits))
             ), reported_usage AS (
                SELECT created_at, model, 'proxy:' || backend AS source, input_tokens, output_tokens,
                       reasoning_tokens, total_tokens, 0 AS cost_micros, cached_input_tokens, unreported_token_fields
                FROM pending p WHERE created_at >= (SELECT cutoff FROM limits) {pending_only}"
        );
        if !settled.is_empty() {
            let optional = |name: &'static str, default| {
                if settled.contains(name) {
                    name
                } else {
                    default
                }
            };
            let source = optional("source", "'unknown'");
            let reasoning = optional("reasoning_tokens", "0");
            let cost = optional("cost_micros", "0");
            let cached = optional("cached_input_tokens", "0");
            let unreported = optional("unreported_token_fields", "0");
            reported_usage.push_str(&format!(
                " UNION ALL SELECT created_at, model, {source}, input_tokens, output_tokens,
                                   {reasoning}, total_tokens, {cost}, {cached}, {unreported}
                  FROM token_usage WHERE created_at >= (SELECT cutoff FROM limits)"
            ));
        }
        let legacy_since = now.saturating_sub(INFLIGHT_MAX_AGE_SECS);
        let mut legacy_pids = "[]".to_owned();
        if !legacy.is_empty() {
            legacy_pids = live_inflight_pids(conn, legacy_since)?;
            let unreported = if legacy.contains("unreported_token_fields") {
                "unreported_token_fields"
            } else {
                "0"
            };
            let legacy_only = unreceipted("l");
            reported_usage.push_str(&format!(
                " UNION ALL SELECT updated_at, model, 'proxy:' || backend, input_tokens, output_tokens,
                                   reasoning_tokens, total_tokens, 0, cached_input_tokens, {unreported}
                  FROM token_usage_inflight_turns l
                  WHERE updated_at >= (SELECT MAX(cutoff, legacy_since) FROM limits)
                    AND pid IN (SELECT value FROM json_each((SELECT legacy_pids FROM limits)))
                    AND NOT EXISTS (SELECT 1 FROM pending p WHERE
                        p.backend = l.backend AND p.thread_id = l.thread_id AND p.turn_id = l.turn_id)
                    {legacy_only}"
            ));
        }
        reported_usage.push_str(") ");
        Some(Self {
            conn,
            pending: serde_json::to_string(pending).ok()?,
            legacy_since,
            legacy_pids,
            reported_usage,
        })
    }
}

/// Query total usage over a time window. `window_secs=None` means all history;
/// otherwise only the last `window_secs` seconds are counted. A `None` return means storage is unavailable.
pub(crate) fn query_totals(window_secs: Option<u64>) -> Option<UsageTotals> {
    STORE.read(|reader| query_totals_on(reader, window_secs))
}

fn query_totals_on(reader: &UsageReader<'_>, window_secs: Option<u64>) -> Option<UsageTotals> {
    let cutoff = window_secs.map_or(i64::MIN, |w| unix_secs().saturating_sub(w) as i64);
    // TOTAL avoids SQLite's integer SUM overflow. The cast clamps out-of-range
    // totals and keeps ordinary token counts exact within REAL's integer range.
    let sql = format!(
        "{}SELECT COUNT(*), \
               CAST(TOTAL(input_tokens) AS INTEGER), \
               CAST(TOTAL(output_tokens) AS INTEGER), \
               CAST(TOTAL(reasoning_tokens) AS INTEGER), \
               CAST(TOTAL(total_tokens) AS INTEGER), \
               CAST(TOTAL(cost_micros) AS INTEGER), \
               COALESCE(MAX(unreported_token_fields != 0),0) \
               FROM reported_usage",
        reader.reported_usage
    );
    reader
        .conn
        .query_row(
            &sql,
            params![
                cutoff,
                reader.pending,
                reader.legacy_since,
                reader.legacy_pids
            ],
            |row| {
                Ok(UsageTotals {
                    calls: row.get::<_, i64>(0)? as u64,
                    input: row.get::<_, i64>(1)? as u64,
                    output: row.get::<_, i64>(2)? as u64,
                    reasoning: row.get::<_, i64>(3)? as u64,
                    total: row.get::<_, i64>(4)? as u64,
                    incomplete: row.get(6)?,
                })
            },
        )
        .ok()
}

#[derive(Clone, Copy)]
pub(crate) enum UsageGroup {
    Model,
    Source,
}

impl UsageGroup {
    pub(crate) fn column(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Source => "source",
        }
    }
}

/// Query grouped usage over a time window, ordered by total tokens descending.
pub(crate) fn query_grouped(
    window_secs: Option<u64>,
    group: UsageGroup,
) -> Option<Vec<GroupedUsage>> {
    STORE.read(|reader| query_grouped_on(reader, window_secs, group))
}

fn query_grouped_on(
    reader: &UsageReader<'_>,
    window_secs: Option<u64>,
    group: UsageGroup,
) -> Option<Vec<GroupedUsage>> {
    let cutoff = window_secs.map_or(i64::MIN, |w| unix_secs().saturating_sub(w) as i64);
    let column = group.column();
    let sql = format!(
        "{}SELECT {column}, COUNT(*), \
               CAST(TOTAL(input_tokens) AS INTEGER), \
               CAST(TOTAL(output_tokens) AS INTEGER), \
               CAST(TOTAL(reasoning_tokens) AS INTEGER), \
               CAST(TOTAL(total_tokens) AS INTEGER), \
               CAST(TOTAL(cost_micros) AS INTEGER), \
               CAST(TOTAL(cached_input_tokens) AS INTEGER), \
               MAX(unreported_token_fields != 0), \
               MAX((unreported_token_fields & ?5) != 0) = 0 \
               FROM reported_usage \
               GROUP BY {column} ORDER BY 6 DESC",
        reader.reported_usage
    );
    let mut stmt = reader.conn.prepare(&sql).ok()?;
    let cache_fields = LlmReportedTokens::PROMPT_UNREPORTED | LlmReportedTokens::CACHE_UNREPORTED;
    let rows = stmt
        .query_map(
            params![
                cutoff,
                reader.pending,
                reader.legacy_since,
                reader.legacy_pids,
                cache_fields
            ],
            |row| {
                Ok(GroupedUsage {
                    label: row.get::<_, String>(0)?,
                    calls: row.get::<_, i64>(1)? as u64,
                    input: row.get::<_, i64>(2)? as u64,
                    cached_input: row.get::<_, i64>(7)? as u64,
                    output: row.get::<_, i64>(3)? as u64,
                    reasoning: row.get::<_, i64>(4)? as u64,
                    total: row.get::<_, i64>(5)? as u64,
                    incomplete: row.get(8)?,
                    cache_ratio_known: row.get(9)?,
                })
            },
        )
        .ok()?;
    Some(rows.filter_map(|r| r.ok()).collect())
}

/// Aggregate the last `days * 24` hours by local calendar date, newest first.
/// A zero `days` value disables the time cutoff.
pub(crate) fn query_daily_breakdown(days: u64) -> Option<Vec<DailyUsage>> {
    query_daily_impl(days, None)
}

/// Query the most recent N days that have data (one row per day), newest first.
/// Difference from [`query_daily_breakdown`]: that function uses an elapsed-time window; this one has no time window,
/// and just takes the first `limit` days that have data, fitting the "default overview shows the most recent days with data" case.
pub(crate) fn query_recent_days(limit: usize) -> Option<Vec<DailyUsage>> {
    query_daily_impl(0, Some(limit as i64))
}

/// Aggregate usage for the current local calendar day. Returns an all-zero row
/// when no calls were recorded today; `None` when the usage store is unavailable.
pub(crate) fn query_today() -> Option<DailyUsage> {
    query_today_in(&STORE)
}

fn query_today_in(store: &UsageStore) -> Option<DailyUsage> {
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    // Two local days cover today's calendar date even across a DST shift.
    let rows = store.read(|reader| query_daily_on(reader, 2, None))?;
    Some(today_from_rows(rows, &today))
}

/// Legacy in-flight mirrors carry only a PID and have a short lifetime.
const INFLIGHT_MAX_AGE_SECS: i64 = 24 * 3600;

/// Publish the latest cumulative proxy usage until its receipt commits.
pub(crate) fn record_inflight(receipt: &LlmUsageReceipt, model: &str, tokens: LlmReportedTokens) {
    if let Err(error) =
        STORE
            .pending
            .publish(&Snapshot::new(receipt, model, tokens, unix_secs() as i64))
    {
        eprintln!("[TokenUsage] could not publish pending proxy usage: {error}");
    }
}

#[cfg(all(test, unix))]
pub(crate) fn inflight_total_for_test(receipt: &LlmUsageReceipt) -> Option<i64> {
    use rusqlite::OptionalExtension;

    STORE.read(|reader| reader.conn
        .query_row(&format!(
            "{}SELECT total_tokens FROM pending p WHERE backend = ?5 AND thread_id = ?6 AND turn_id = ?7
               AND NOT EXISTS (SELECT 1 FROM token_usage_receipts r
                   WHERE r.backend = p.backend AND r.thread_id = p.thread_id AND r.turn_id = p.turn_id)",
            reader.reported_usage),
            params![i64::MIN, reader.pending, reader.legacy_since, reader.legacy_pids,
                receipt.backend, receipt.thread_id, receipt.turn_id],
            |row| row.get(0),
        )
        .optional()
        .unwrap())
}

#[cfg(test)]
fn record_inflight_on(
    conn: &Connection,
    pid: u32,
    receipt: &LlmUsageReceipt,
    model: &str,
    tokens: LlmReportedTokens,
    updated_at: i64,
) -> rusqlite::Result<()> {
    let input = tokens.prompt_tokens.unwrap_or(0);
    let output = tokens.completion_tokens.unwrap_or(0);
    let total = input.saturating_add(output);
    conn.execute(
        "INSERT INTO token_usage_inflight_turns (backend, thread_id, turn_id, pid, updated_at, model, \
         input_tokens, output_tokens, reasoning_tokens, total_tokens, cached_input_tokens, \
         unreported_token_fields) \
         SELECT ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12 \
         WHERE NOT EXISTS (SELECT 1 FROM token_usage_receipts \
                           WHERE backend = ?1 AND thread_id = ?2 AND turn_id = ?3) \
         ON CONFLICT(backend, thread_id, turn_id) DO UPDATE SET \
         pid=excluded.pid, updated_at=excluded.updated_at, model=excluded.model, \
         input_tokens=excluded.input_tokens, output_tokens=excluded.output_tokens, \
         reasoning_tokens=excluded.reasoning_tokens, total_tokens=excluded.total_tokens, \
         cached_input_tokens=excluded.cached_input_tokens, \
         unreported_token_fields=excluded.unreported_token_fields",
        params![
            receipt.backend,
            receipt.thread_id,
            receipt.turn_id,
            pid,
            updated_at,
            model,
            sqlite_count(input),
            sqlite_count(output),
            sqlite_count(tokens.reasoning_tokens.unwrap_or(0)),
            sqlite_count(total),
            sqlite_count(tokens.cached_prompt_tokens.unwrap_or(0)),
            tokens.unreported_fields(),
        ],
    )?;
    Ok(())
}

#[cfg(test)]
fn clear_inflight_on(
    conn: &Connection,
    pid: u32,
    receipt: &LlmUsageReceipt,
) -> rusqlite::Result<()> {
    conn.execute(
        "DELETE FROM token_usage_inflight_turns \
         WHERE backend = ?1 AND thread_id = ?2 AND turn_id = ?3 AND pid = ?4",
        params![receipt.backend, receipt.thread_id, receipt.turn_id, pid],
    )?;
    Ok(())
}

fn live_inflight_pids(conn: &Connection, cutoff: i64) -> Option<String> {
    let mut stmt = conn
        .prepare_cached(
            "SELECT DISTINCT pid FROM token_usage_inflight_turns WHERE updated_at >= ?1",
        )
        .ok()?;
    let live_pids: Vec<u32> = stmt
        .query_map([cutoff], |row| row.get(0))
        .ok()?
        .filter_map(Result::ok)
        .filter(|pid| process_alive(*pid))
        .collect();
    serde_json::to_string(&live_pids).ok()
}

/// Remove in-flight rows whose owner died or outlived any plausible turn.
fn prune_inflight(conn: &Connection) {
    let now = unix_secs() as i64;
    let mut stale = Vec::new();
    if let Ok(mut stmt) = conn.prepare(
        "SELECT backend, thread_id, turn_id, pid, updated_at FROM token_usage_inflight_turns",
    ) {
        if let Ok(rows) = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, u32>(3)?,
                row.get::<_, i64>(4)?,
            ))
        }) {
            for (backend, thread, turn, pid, updated_at) in rows.flatten() {
                if now.saturating_sub(updated_at) > INFLIGHT_MAX_AGE_SECS || !process_alive(pid) {
                    stale.push((backend, thread, turn, pid, updated_at));
                }
            }
        }
    }
    for (backend, thread, turn, pid, updated_at) in stale {
        let _ = conn.execute(
            "DELETE FROM token_usage_inflight_turns WHERE backend = ?1 AND thread_id = ?2 AND turn_id = ?3 \
             AND pid = ?4 AND updated_at = ?5",
            params![backend, thread, turn, pid, updated_at],
        );
    }
}

#[cfg(unix)]
fn process_alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // Only ESRCH proves there is no process with this PID.
    let signalled = unsafe { libc::kill(pid, 0) == 0 };
    signalled || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

#[cfg(not(unix))]
fn process_alive(_pid: u32) -> bool {
    true
}

/// Pick the row for `today`'s local date, falling back to an empty day.
fn today_from_rows(rows: Vec<DailyUsage>, today: &str) -> DailyUsage {
    rows.into_iter()
        .find(|row| row.day == today)
        .unwrap_or_else(|| DailyUsage {
            day: today.to_owned(),
            calls: 0,
            input: 0,
            cached_input: 0,
            output: 0,
            reasoning: 0,
            total: 0,
            incomplete: false,
            cache_ratio_known: true,
        })
}

/// Internal implementation of per-day usage aggregation.
///
/// - `days > 0`: count the last `days * 24` hours (`cutoff = now - days*86400`).
/// - `limit > 0`: keep only the first `limit` days that have data (`ORDER BY day DESC LIMIT limit`).
fn query_daily_impl(days: u64, limit: Option<i64>) -> Option<Vec<DailyUsage>> {
    STORE.read(|reader| query_daily_on(reader, days, limit))
}

fn query_daily_on(
    reader: &UsageReader<'_>,
    days: u64,
    limit: Option<i64>,
) -> Option<Vec<DailyUsage>> {
    // days=0 disables the cutoff; positive values count the last days*24 hours.
    let cutoff = if days == 0 {
        0i64
    } else {
        unix_secs().saturating_sub(days.saturating_mul(86_400)) as i64
    };
    let limit_clause = match limit {
        Some(n) if n > 0 => format!("LIMIT {n}"),
        _ => String::new(),
    };
    // Use 'localtime' to convert UTC epoch seconds to the local date before grouping; otherwise calls made in the
    // small hours of UTC+8 get attributed to the previous day, making "today's usage" show up as yesterday.
    let sql = format!(
        "{}SELECT DATE(created_at, 'unixepoch', 'localtime') AS day, \
               COUNT(*), \
               CAST(TOTAL(input_tokens) AS INTEGER), \
               CAST(TOTAL(output_tokens) AS INTEGER), \
               CAST(TOTAL(reasoning_tokens) AS INTEGER), \
               CAST(TOTAL(total_tokens) AS INTEGER), \
               CAST(TOTAL(cost_micros) AS INTEGER), \
               CAST(TOTAL(cached_input_tokens) AS INTEGER), \
               MAX(unreported_token_fields != 0), \
               MAX((unreported_token_fields & ?5) != 0) = 0 \
        FROM reported_usage \
        GROUP BY day \
        ORDER BY day DESC {limit_clause}",
        reader.reported_usage
    );
    let mut stmt = match reader.conn.prepare(&sql) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[TokenUsage] prepare daily query failed: {e}");
            return None;
        }
    };
    let cache_fields = LlmReportedTokens::PROMPT_UNREPORTED | LlmReportedTokens::CACHE_UNREPORTED;
    let rows = match stmt.query_map(
        params![
            cutoff,
            reader.pending,
            reader.legacy_since,
            reader.legacy_pids,
            cache_fields
        ],
        |row| {
            Ok(DailyUsage {
                day: row.get::<_, String>(0)?,
                calls: row.get::<_, i64>(1)? as u64,
                input: row.get::<_, i64>(2)? as u64,
                cached_input: row.get::<_, i64>(7)? as u64,
                output: row.get::<_, i64>(3)? as u64,
                reasoning: row.get::<_, i64>(4)? as u64,
                total: row.get::<_, i64>(5)? as u64,
                incomplete: row.get(8)?,
                cache_ratio_known: row.get(9)?,
            })
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[TokenUsage] query daily rows failed: {e}");
            return None;
        }
    };
    Some(rows.filter_map(|r| r.ok()).collect())
}

/// Database file path (displayed by `/usage`).
pub(crate) fn store_path() -> PathBuf {
    static PATH: LazyLock<PathBuf> = LazyLock::new(db_path);
    PATH.clone()
}

/// Format cost_micros (micro-dollars) as a human-readable string. 1 USD = 1,000,000 μ$.
pub(crate) fn format_cost(micros: u64) -> String {
    if micros >= 100_000_000 {
        // ≥ $100: show whole dollars
        format!("${}", micros / 1_000_000)
    } else if micros >= 1_000_000 {
        // $1 – $99.99: show dollars with two decimal places
        let dol = micros / 1_000_000;
        let cent = (micros % 1_000_000) / 10_000;
        format!("${}.{:02}", dol, cent)
    } else if micros >= 10_000 {
        // 1¢ – 99.99¢: show cents
        let c = micros / 10_000;
        let f = (micros % 10_000) / 100;
        if f == 0 {
            format!("{}¢", c)
        } else {
            format!("{}.{:02}¢", c, f)
        }
    } else if micros > 0 {
        // < 1¢
        format!("{:.2}¢", micros as f64 / 10_000.0)
    } else {
        "0".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt_for_turn(turn_id: &str) -> LlmUsageReceipt {
        LlmUsageReceipt {
            backend: "codex",
            thread_id: "thread".to_owned(),
            turn_id: turn_id.to_owned(),
        }
    }

    struct UsageFixture(PathBuf);

    impl UsageFixture {
        fn new() -> Self {
            let directory = std::env::temp_dir().join(format!("a-usage-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&directory).unwrap();
            Self(directory)
        }

        fn path(&self) -> PathBuf {
            self.0.join("usage.db")
        }

        fn writer(&self) -> Connection {
            open_store(Some(&self.path())).unwrap()
        }

        fn store(&self) -> UsageStore {
            UsageStore::new(Some(self.path()))
        }
    }

    impl Drop for UsageFixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[cfg(feature = "serve")]
    fn assert_today_endpoint(path: &Path, calls: u64, total: u64) {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ai::serve::tests::today_usage_reports_local_day_totals",
                "--nocapture",
            ])
            .env(TEST_DB_ENV, path)
            .env("A_TEST_EXPECTED_TODAY_USAGE", format!("{calls}:{total}"))
            .env("TZ", "UTC+10")
            .output()
            .unwrap();
        assert_fixture_passed(output);
    }

    #[cfg(any(feature = "serve", unix))]
    fn assert_fixture_passed(output: std::process::Output) {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "usage subprocess: {}\n{stdout}\n{stderr}",
            output.status
        );
    }

    #[test]
    fn token_usage_test_store_is_in_memory() {
        let mut writer = lock_connection(&STORE.writer);
        let conn = store_connection(&mut writer, None).expect("test usage store should initialize");
        assert_eq!(conn.path(), Some(""));
    }

    #[test]
    fn token_usage_migration_retries_after_a_write_lock() {
        let uri = format!(
            "file:usage-{}?mode=memory&cache=shared",
            uuid::Uuid::new_v4()
        );
        let writer = Connection::open(&uri).unwrap();
        let locker = Connection::open(&uri).unwrap();
        writer.busy_timeout(std::time::Duration::ZERO).unwrap();
        locker
            .execute_batch(
                "CREATE TABLE token_usage (
                input_tokens INTEGER NOT NULL,
                cost_micros INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                cached_input_tokens INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO token_usage (input_tokens) VALUES (25);
            CREATE TABLE token_usage_inflight_turns (total_tokens INTEGER NOT NULL);
            INSERT INTO token_usage_inflight_turns (total_tokens) VALUES (30);
            BEGIN IMMEDIATE;",
            )
            .unwrap();
        let error = migrate_token_usage_columns(&writer)
            .unwrap_err()
            .to_string();
        assert!(error.contains("locked"), "{error}");
        locker.execute_batch("ROLLBACK;").unwrap();
        migrate_token_usage_columns(&writer).unwrap();
        writer
            .execute(
                "INSERT INTO token_usage (input_tokens, unreported_token_fields) VALUES (10, 8)",
                [],
            )
            .unwrap();
        let rows: Vec<(i64, i64, String)> = writer
            .prepare("SELECT input_tokens, unreported_token_fields, source FROM token_usage ORDER BY rowid")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            rows,
            [(25, 0, "unknown".to_owned()), (10, 8, "unknown".to_owned())]
        );
        let pending: (i64, i64) = writer
            .query_row(
                "SELECT total_tokens, unreported_token_fields FROM token_usage_inflight_turns",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(pending, (30, 0));
    }

    #[test]
    fn token_usage_attribution_and_receipts_survive_reopening_and_rollback() {
        use aios_kernel::kernel::KernelInternal;
        use aios_kernel::local::LocalOS;
        use aios_kernel::primitives::{LlmOps, LlmUsageAttribution, LlmUsageReceipt};

        let file = std::env::temp_dir().join(format!("a-usage-{}.sqlite", uuid::Uuid::new_v4()));
        let mut kernel = LocalOS::new();
        let pid = kernel.begin_foreground("fixture".to_owned(), String::new(), 10, 0, None);
        for (source, turn) in [("subagent:traecli", "turn-a"), ("proxy:traecli", "turn-b")] {
            kernel.llm_account_reported_attributed(
                pid,
                "actual-model".to_owned(),
                LlmReportedTokens {
                    prompt_tokens: Some(25),
                    ..Default::default()
                },
                LlmUsageAttribution {
                    source: Some(source),
                    receipt: Some(LlmUsageReceipt {
                        backend: "traecli",
                        thread_id: "thread".to_owned(),
                        turn_id: turn.to_owned(),
                    }),
                },
            );
        }
        let records = kernel.llm_usage_drain_since(0);
        let mut first = Connection::open(&file).unwrap();
        init_store_schema(&first).unwrap();
        assert_eq!(insert_records(&mut first, [(10, &records[0])]).unwrap(), 1);
        drop(first);

        let mut second = Connection::open(&file).unwrap();
        second.execute_batch(
            "CREATE TRIGGER fixture_reject BEFORE INSERT ON token_usage BEGIN SELECT RAISE(ABORT, 'fixture'); END;",
        ).unwrap();
        assert!(insert_records(&mut second, records.iter().map(|r| (20, r))).is_err());
        second
            .execute_batch("DROP TRIGGER fixture_reject;")
            .unwrap();
        assert_eq!(
            insert_records(&mut second, records.iter().map(|r| (20, r))).unwrap(),
            1
        );
        let sources: Vec<(String, i64)> = second
            .prepare("SELECT source, input_tokens FROM token_usage ORDER BY id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            sources,
            [
                ("subagent:traecli".to_owned(), 25),
                ("proxy:traecli".to_owned(), 25)
            ]
        );
        second.execute("DELETE FROM token_usage", []).unwrap();
        assert_eq!(
            insert_records(&mut second, records.iter().map(|r| (30, r))).unwrap(),
            0
        );
        drop(second);
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn token_usage_sqlite_counts_saturate_without_sum_failure() {
        let conn = Connection::open_in_memory().unwrap();
        let (single, combined): (i64, i64) = conn
            .query_row(
                "WITH usage(value) AS (VALUES (?1), (?2))
             SELECT MAX(value), CAST(TOTAL(value) AS INTEGER) FROM usage",
                params![sqlite_count(u64::MAX), 1000_i64],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(single, i64::MAX);
        assert_eq!(combined, i64::MAX);
    }

    #[test]
    fn token_usage_today_picks_the_local_day_row_and_falls_back_to_zero() {
        let day = |name: &str, total: u64| DailyUsage {
            day: name.to_owned(),
            calls: 1,
            input: 2,
            cached_input: 1,
            output: 3,
            reasoning: 1,
            total,
            incomplete: false,
            cache_ratio_known: true,
        };
        let picked = today_from_rows(
            vec![day("2026-12-27", 100), day("2026-12-28", 42)],
            "2026-12-28",
        );
        assert_eq!(picked.day, "2026-12-28");
        assert_eq!(picked.total, 42);
        let empty = today_from_rows(vec![day("2026-12-27", 100)], "2026-12-28");
        assert_eq!(empty.day, "2026-12-28");
        assert_eq!(
            (
                empty.calls,
                empty.input,
                empty.output,
                empty.reasoning,
                empty.total
            ),
            (0, 0, 0, 0, 0)
        );
        assert!(!empty.incomplete);
    }

    #[cfg(unix)]
    #[test]
    fn inflight_proxy_usage_joins_day_totals_until_cleared_or_dead() {
        let conn = Connection::open_in_memory().unwrap();
        init_store_schema(&conn).unwrap();
        let now = unix_secs() as i64;
        conn.execute(
            "INSERT INTO token_usage (created_at, model, input_tokens, output_tokens, reasoning_tokens, \
             total_tokens, cost_micros, cached_input_tokens, unreported_token_fields, source) \
             VALUES (?1, 'model', 100, 50, 10, 150, 0, 0, 0, 'proxy:codex')",
            params![now],
        )
        .unwrap();
        let live_pid = std::process::id();
        let receipt = receipt_for_turn("live");
        record_inflight_on(
            &conn,
            live_pid,
            &receipt,
            "gpt-6.2-sol",
            LlmReportedTokens {
                prompt_tokens: Some(1000),
                completion_tokens: Some(200),
                reasoning_tokens: Some(50),
                cached_prompt_tokens: None,
            },
            now,
        )
        .unwrap();
        let daily = || {
            let reader = UsageReader::new(&conn, &[], now).unwrap();
            query_daily_on(&reader, 2, None).expect("daily rows")
        };
        let rows = daily();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            (
                rows[0].calls,
                rows[0].input,
                rows[0].output,
                rows[0].reasoning,
                rows[0].total
            ),
            (2, 1100, 250, 60, 1350)
        );
        assert!(rows[0].incomplete);
        // A dead process's leftover row is excluded even before the writer prunes it.
        record_inflight_on(
            &conn,
            0,
            &receipt_for_turn("dead"),
            "gpt-6.2-sol",
            LlmReportedTokens {
                prompt_tokens: Some(9999),
                ..Default::default()
            },
            now,
        )
        .unwrap();
        let rows = daily();
        assert_eq!((rows[0].calls, rows[0].total), (2, 1350));
        clear_inflight_on(&conn, live_pid, &receipt).unwrap();
        let rows = daily();
        assert_eq!((rows[0].calls, rows[0].total), (1, 150));
    }

    #[test]
    fn inflight_proxy_usage_retries_after_sqlite_write_contention() {
        let fixture = UsageFixture::new();
        let store = fixture.store();
        let mut locker = fixture.writer();
        let counts = || {
            let day = query_today_in(&store).unwrap();
            (day.calls, day.total)
        };
        let tokens = LlmReportedTokens {
            prompt_tokens: Some(25),
            completion_tokens: Some(5),
            ..Default::default()
        };
        let now = unix_secs() as i64;
        let first = Snapshot::new(&receipt_for_turn("single"), "model", tokens, now);
        let changing = receipt_for_turn("changing");
        // Include a committed mirror from an earlier version. The current
        // snapshot must supersede it while the SQLite writer is still locked.
        record_inflight_on(&locker, std::process::id(), &changing, "model", tokens, now).unwrap();
        let write_lock = locker
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .unwrap();
        store.pending.publish(&first).unwrap();
        store
            .pending
            .publish(&Snapshot::new(&changing, "model", tokens, now))
            .unwrap();
        let latest = Snapshot::new(
            &changing,
            "model",
            LlmReportedTokens {
                completion_tokens: Some(7),
                ..tokens
            },
            now,
        );
        store.pending.publish(&latest).unwrap();
        let records = [
            first.recovered_record().unwrap(),
            latest.recovered_record().unwrap(),
        ];
        assert!(store.persist(&records).unwrap_err().contains("locked"));
        assert_eq!(counts(), (2, 62));
        #[cfg(feature = "serve")]
        assert_today_endpoint(&fixture.path(), 2, 62);
        write_lock.rollback().unwrap();

        #[cfg(feature = "serve")]
        assert_today_endpoint(&fixture.path(), 2, 62);
        assert_eq!(store.persist(&records).unwrap(), 2);
        assert_eq!(counts(), (2, 62));
        assert!(store.pending.read(now).unwrap().is_empty());
        #[cfg(feature = "serve")]
        assert_today_endpoint(&fixture.path(), 2, 62);
    }

    #[test]
    fn inflight_proxy_usage_keeps_its_day_after_midnight_retry_or_recovery() {
        for recover in [false, true] {
            let fixture = UsageFixture::new();
            let store = fixture.store();
            let mut writer = fixture.writer();
            let (midnight, original_day): (i64, String) = writer
                .query_row(
                    "SELECT unixepoch(date('now', 'localtime'), 'utc'), date('now', 'localtime', '-1 day')",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            let published_at = midnight - 1;
            let retry_at = midnight + 1;
            let receipt = receipt_for_turn("across-midnight");
            let tokens = LlmReportedTokens {
                prompt_tokens: Some(25),
                completion_tokens: Some(5),
                ..Default::default()
            };
            let snapshot = Snapshot::new(&receipt, "model", tokens, published_at);
            let records = [snapshot.recovered_record().unwrap()];
            let assert_day = || {
                store
                    .read(|reader| {
                        let days = query_daily_on(reader, 0, None).unwrap();
                        assert_eq!(days.len(), 1);
                        let day = &days[0];
                        assert_eq!(day.day, original_day);
                        assert_eq!(
                            (day.calls, day.input, day.output, day.total),
                            (1, 25, 5, 30)
                        );
                        let totals = query_totals_on(reader, None).unwrap();
                        assert_eq!((totals.calls, totals.total), (1, 30));
                        Some(())
                    })
                    .unwrap();
            };
            let lock = writer
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .unwrap();
            store.pending.publish(&snapshot).unwrap();
            assert!(
                store
                    .persist_at(&records, published_at)
                    .unwrap_err()
                    .contains("locked")
            );
            assert_day();
            lock.rollback().unwrap();

            store
                .pending
                .publish(&Snapshot::new(&receipt, "model", tokens, retry_at))
                .unwrap();
            assert_day();
            if recover {
                let exited = [&snapshot.owner].into_iter().collect();
                store
                    .recover_abandoned_on(&fixture.path(), published_at, &exited)
                    .unwrap();
            } else {
                assert_eq!(store.persist_at(&records, retry_at).unwrap(), 1);
            }
            assert_day();
            let stored: (i64, i64) = writer
                .query_row(
                    "SELECT created_at, (SELECT COUNT(*) FROM token_usage_receipts) FROM token_usage",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert_eq!(stored, (published_at, 1));
            assert!(store.pending.read(0).unwrap().is_empty());
            assert_eq!(store.persist_at(&records, retry_at).unwrap(), 0);
            assert_day();
        }
    }

    #[test]
    fn inflight_proxy_usage_survives_rollback_and_is_replaced_on_receipt_commit() {
        use aios_kernel::{
            kernel::KernelInternal,
            local::LocalOS,
            primitives::{LlmOps, LlmUsageAttribution},
        };

        let fixture = UsageFixture::new();
        let mut writer = fixture.writer();
        let store = fixture.store();
        let assert_counts = |reader: &UsageReader<'_>, calls, total| {
            let days = query_daily_on(reader, 2, None).unwrap();
            let daily = days
                .iter()
                .fold((0, 0), |(calls, total), day| {
                    (calls + day.calls, total + day.total)
                });
            assert_eq!(daily, (calls, total));
            for day in &days {
                assert_eq!(day.cached_input, 2 * day.calls);
                assert!(day.cache_ratio_known);
                assert!(day.incomplete);
            }
            let overview = query_totals_on(reader, None).unwrap();
            assert_eq!((overview.calls, overview.total), (calls, total));
            assert!(overview.incomplete);
            for (group, label) in [
                (UsageGroup::Model, "model"),
                (UsageGroup::Source, "proxy:codex"),
            ] {
                let rows = query_grouped_on(reader, Some(86_400), group).unwrap();
                assert_eq!(rows.len(), 1);
                let row = &rows[0];
                assert_eq!(
                    (row.label.as_str(), row.calls, row.total),
                    (label, calls, total)
                );
                assert_eq!(row.cached_input, 2 * calls);
                assert!(row.cache_ratio_known);
                assert!(row.incomplete);
            }
        };
        let assert_store_counts = |calls, total| {
            store
                .read(|reader| Some(assert_counts(reader, calls, total)))
                .unwrap();
        };
        let receipt = receipt_for_turn("first");
        let next_receipt = receipt_for_turn("next");
        let tokens = LlmReportedTokens {
            prompt_tokens: Some(25),
            completion_tokens: Some(5),
            cached_prompt_tokens: Some(2),
            ..Default::default()
        };
        let mut kernel = LocalOS::new();
        let pid = kernel.begin_foreground("fixture".to_owned(), String::new(), 10, 0, None);
        let record = kernel.llm_prepare_reported_usage(
            pid,
            "model".to_owned(),
            tokens,
            LlmUsageAttribution {
                source: Some("proxy:codex"),
                receipt: Some(receipt.clone()),
            },
        );
        let records = std::slice::from_ref(&record);
        let now = unix_secs() as i64;
        let first = Snapshot::new(&receipt, "model", tokens, now);
        store.pending.publish(&first).unwrap();
        assert_store_counts(1, 30);

        let settling = writer.transaction().unwrap();
        assert_eq!(insert_records_on(&settling, [(now, &record)]).unwrap(), 1);
        assert_store_counts(1, 30);
        settling.rollback().unwrap();

        // Reject the usage row after the receipt insert has fired its delete trigger.
        writer.execute_batch(
            "CREATE TRIGGER fixture_reject BEFORE INSERT ON token_usage BEGIN SELECT RAISE(ABORT, 'fixture'); END;",
        ).unwrap();
        let error = store.persist(records).unwrap_err();
        assert!(error.contains("fixture"));
        assert_store_counts(1, 30);

        // A follow-up turn can publish usage from the same process while the first is pending.
        let next = Snapshot::new(&next_receipt, "model", tokens, now);
        store.pending.publish(&next).unwrap();
        writer
            .execute_batch("DROP TRIGGER fixture_reject;")
            .unwrap();
        let pending = store.pending.read(now).unwrap();
        let reader = open_usage_reader(&fixture.path()).unwrap();
        let snapshot = reader.unchecked_transaction().unwrap();
        let pinned = UsageReader::new(&snapshot, &pending, now).unwrap();
        assert_counts(&pinned, 2, 60);
        assert_eq!(store.persist(records).unwrap(), 1);
        assert_counts(&pinned, 2, 60);
        snapshot.commit().unwrap();
        assert_store_counts(2, 60);

        // A replay may publish again, but the committed receipt masks it
        // immediately, even before the duplicate settlement cleans it up.
        store.pending.publish(&first).unwrap();
        assert_store_counts(2, 60);
        assert_eq!(store.persist(records).unwrap(), 0);
        assert_store_counts(2, 60);
        assert_eq!(
            store.persist(&[next.recovered_record().unwrap()]).unwrap(),
            1
        );
        assert!(store.pending.read(now).unwrap().is_empty());
        assert_store_counts(2, 60);
    }

    #[test]
    fn inflight_proxy_usage_reads_unmigrated_history_and_expires_stale_snapshots() {
        let fixture = UsageFixture::new();
        let now = unix_secs() as i64;
        let mut locker = Connection::open(fixture.path()).unwrap();
        locker.pragma_update(None, "journal_mode", "WAL").unwrap();
        locker
            .execute_batch(
                "CREATE TABLE token_usage (
                created_at INTEGER NOT NULL, model TEXT NOT NULL, input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL, total_tokens INTEGER NOT NULL
             );",
            )
            .unwrap();
        locker
            .execute(
                "INSERT INTO token_usage VALUES (?1, 'old-model', 10, 10, 20)",
                [now],
            )
            .unwrap();
        let lock = locker
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .unwrap();
        let store = fixture.store();
        let tokens = LlmReportedTokens {
            prompt_tokens: Some(25),
            completion_tokens: Some(5),
            ..Default::default()
        };
        let current = Snapshot::new(&receipt_for_turn("fresh"), "model", tokens, now);
        store.pending.publish(&current).unwrap();
        store
            .pending
            .publish(&Snapshot::new(
                &receipt_for_turn("stale"),
                "model",
                tokens,
                now.saturating_sub(retention_secs()).saturating_sub(1),
            ))
            .unwrap();
        let today = query_today_in(&store).unwrap();
        assert_eq!((today.calls, today.total), (2, 50));
        let sources = store
            .read(|reader| query_grouped_on(reader, None, UsageGroup::Source))
            .unwrap();
        assert_eq!(
            (sources[1].label.as_str(), sources[1].total),
            ("unknown", 20)
        );
        assert!(!sources[1].incomplete);
        lock.rollback().unwrap();
        assert_eq!(
            store
                .persist(&[current.recovered_record().unwrap()])
                .unwrap(),
            1
        );
        let today = query_today_in(&store).unwrap();
        assert_eq!((today.calls, today.total), (2, 50));
    }

    #[cfg(unix)]
    const CHILD_FIXTURE_ENV: &str = "A_TEST_USAGE_CHILD_FIXTURE";

    #[cfg(unix)]
    #[test]
    fn inflight_proxy_usage_is_recovered_after_a_child_settlement_timeout() {
        let fixture = UsageFixture::new();
        let mut locker = fixture.writer();
        let lock = locker
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ai::tools::storage::token_usage_store::tests::inflight_proxy_usage_child_fixture",
                "--nocapture",
            ])
            .env(TEST_DB_ENV, fixture.path())
            .env(CHILD_FIXTURE_ENV, "1")
            .output()
            .unwrap();
        assert_fixture_passed(output);

        let store = fixture.store();
        let counts = || {
            let day = query_today_in(&store).unwrap();
            (day.calls, day.total)
        };
        // The child has exited and the main database is still locked.
        assert_eq!(counts(), (1, 30));
        #[cfg(feature = "serve")]
        assert_today_endpoint(&fixture.path(), 1, 30);
        lock.rollback().unwrap();

        assert_eq!(counts(), (1, 30));
        let committed: (i64, i64, i64) = locker
            .query_row(
                "SELECT (SELECT COUNT(*) FROM token_usage_receipts), COUNT(*), TOTAL(total_tokens)
             FROM token_usage",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get::<_, f64>(2)? as i64)),
            )
            .unwrap();
        assert_eq!(committed, (1, 1, 30));
        assert!(store.pending.read(0).unwrap().is_empty());
        assert_eq!(counts(), (1, 30));
    }

    #[cfg(unix)]
    #[test]
    fn inflight_proxy_usage_child_fixture() {
        use crate::ai::{
            request::LlmUsageAccount,
            tools::task_tools::{UsageSettlement, flush_pending_usage_settlements},
        };
        use aios_kernel::{kernel::new_shared_kernel, local::LocalOS};
        use std::time::Instant;

        if std::env::var_os(CHILD_FIXTURE_ENV).is_none() {
            return;
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let os = new_shared_kernel(LocalOS::new());
            let account = LlmUsageAccount::capture_for_sync_external(&os).unwrap();
            let settle = UsageSettlement::new(account, "model".into(), "proxy:codex").unwrap();
            let receipt = receipt_for_turn("timeout");
            let tokens = LlmReportedTokens {
                prompt_tokens: Some(25),
                completion_tokens: Some(5),
                ..Default::default()
            };
            settle.report(None, tokens, Some(receipt));
        });
        let deadline = Instant::now() + Duration::from_millis(100);
        flush_pending_usage_settlements(deadline, true).unwrap_err();
        runtime.shutdown_timeout(deadline.saturating_duration_since(Instant::now()));
    }

    #[test]
    fn test_format_cost() {
        assert_eq!(format_cost(0), "0");
        assert_eq!(format_cost(5000), "0.50¢"); // 0.5¢
        assert_eq!(format_cost(10_000), "1¢");
        assert_eq!(format_cost(15_000), "1.50¢");
        assert_eq!(format_cost(100_000), "10¢");
        assert_eq!(format_cost(1_000_000), "$1.00");
        assert_eq!(format_cost(1_500_000), "$1.50");
        assert_eq!(format_cost(100_000_000), "$100");
    }
}
