//! Bounded, turn-local provenance for ordinary `read_file` results.
//!
//! Fingerprints come from the reader's original content and rendering metadata,
//! never from parsing display prefixes, notices, or historical tool archives.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

const MAX_READ_SNAPSHOTS: usize = 64;
const MAX_SNAPSHOT_LINES: usize = 512;

#[derive(Clone, Debug)]
pub(crate) struct ReadSnapshot {
    pub(crate) path: PathBuf,
    pub(crate) start: usize,
    pub(crate) lines: Vec<[u8; 32]>,
    pub(crate) arguments_digest: [u8; 32],
    pub(crate) result_digest: [u8; 32],
}

#[derive(Default)]
pub(crate) struct ReadEvidenceStore {
    snapshots: VecDeque<ReadSnapshot>,
}

pub(crate) fn text_digest(text: &str) -> [u8; 32] {
    Sha256::digest(text.as_bytes()).into()
}

impl ReadEvidenceStore {
    pub(crate) fn discard(&mut self, path: &Path) {
        self.snapshots.retain(|snapshot| snapshot.path != path);
    }

    pub(crate) fn record(
        &mut self,
        path: &Path,
        arguments: &Value,
        content: &str,
        start: usize,
        complete_lines: usize,
        result: &str,
    ) {
        self.discard(path);
        let lines = content
            .lines()
            .skip(start)
            .take(complete_lines.min(MAX_SNAPSHOT_LINES))
            .map(text_digest)
            .collect::<Vec<_>>();
        if lines.is_empty() {
            return;
        }
        self.snapshots.push_back(ReadSnapshot {
            path: path.to_path_buf(),
            start: start.saturating_add(1),
            lines,
            arguments_digest: text_digest(&arguments.to_string()),
            result_digest: text_digest(result),
        });
        while self.snapshots.len() > MAX_READ_SNAPSHOTS {
            self.snapshots.pop_front();
        }
    }

    pub(crate) fn snapshots(&self) -> Vec<ReadSnapshot> {
        self.snapshots.iter().cloned().collect()
    }
}

/// An unsupported or failed later read cannot leave an older window looking current.
pub(crate) fn discard(path: &Path) {
    if let Some(context) = crate::ai::driver::runtime_ctx::try_current()
        && let Ok(mut evidence) = context.read_evidence.lock()
    {
        evidence.discard(path);
    }
}

pub(crate) fn record(
    path: &Path,
    arguments: &Value,
    content: &str,
    start: usize,
    complete_lines: usize,
    result: &str,
) {
    // Do not bind bytes to a symlink whose target may change independently.
    // Only plain, absolute file identities are supported by this store.
    if !path.is_absolute()
        || std::fs::canonicalize(path).ok().as_deref() != Some(path)
        || !std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file())
    {
        return;
    }
    if let Some(context) = crate::ai::driver::runtime_ctx::try_current()
        && let Ok(mut evidence) = context.read_evidence.lock()
    {
        evidence.record(path, arguments, content, start, complete_lines, result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn citation_drift_snapshot_preserves_source_prefixes_and_notice_shaped_lines() {
        let mut evidence = ReadEvidenceStore::default();
        let content = "     1\tactual source\n... [truncated: source text]\n尾行";
        evidence.record(
            Path::new("/source"),
            &Value::Null,
            content,
            0,
            3,
            "rendered",
        );
        let snapshots = evidence.snapshots();
        assert_eq!(snapshots[0].lines.len(), 3);
        assert_eq!(snapshots[0].lines[0], text_digest("     1\tactual source"));
        assert_eq!(
            snapshots[0].lines[1],
            text_digest("... [truncated: source text]")
        );
    }

    #[test]
    fn citation_drift_snapshot_only_keeps_complete_shown_lines() {
        let mut evidence = ReadEvidenceStore::default();
        evidence.record(
            Path::new("/source"),
            &Value::Null,
            "first\npartial\nunseen",
            0,
            1,
            "first\npart…",
        );
        let snapshots = evidence.snapshots();
        assert_eq!(snapshots[0].lines, vec![text_digest("first")]);
        evidence.record(
            Path::new("/source"),
            &Value::Null,
            "first\nsecond",
            1,
            1,
            "second",
        );
        assert_eq!(evidence.snapshots()[0].start, 2);
        assert_eq!(evidence.snapshots()[0].lines, vec![text_digest("second")]);
        evidence.discard(Path::new("/source"));
        assert!(evidence.snapshots().is_empty());
    }

    #[test]
    fn citation_drift_snapshot_storage_is_bounded() {
        let mut evidence = ReadEvidenceStore::default();
        let content = "line\n".repeat(MAX_SNAPSHOT_LINES + 1);
        for index in 0..=MAX_READ_SNAPSHOTS {
            evidence.record(
                &PathBuf::from(format!("/{index}")),
                &Value::Null,
                &content,
                0,
                usize::MAX,
                "result",
            );
        }
        let snapshots = evidence.snapshots();
        assert_eq!(snapshots.len(), MAX_READ_SNAPSHOTS);
        assert!(
            snapshots
                .iter()
                .all(|snapshot| snapshot.lines.len() == MAX_SNAPSHOT_LINES)
        );
        assert_eq!(snapshots[0].path, Path::new("/1"));
    }
}
