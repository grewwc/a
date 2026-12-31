//! Confined source excerpts, separate from the session media route.

use std::{
    ffi::{CStr, CString, OsStr},
    fs::File,
    io::{self, Read},
    os::unix::{
        ffi::OsStrExt,
        fs::MetadataExt,
        io::{AsRawFd, FromRawFd},
    },
    path::{Component, Path as FsPath},
};

use super::*;

const MAX_SOURCE_BYTES: u64 = 1024 * 1024;
const MAX_PATH_BYTES: usize = 4096;
const MAX_CHECK_PATHS: usize = 64;
const DEFAULT_LINES: usize = 200;
const CONTEXT_LINES: usize = 100;

#[derive(Deserialize)]
pub(super) struct SourceQuery {
    path: String,
    line: Option<String>,
}

#[derive(Debug, Serialize)]
struct SourcePreview {
    path: String,
    content: String,
    start_line: usize,
    truncated: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum Reject {
    BadPath,
    BadLine,
    Forbidden,
    Missing,
    Ambiguous,
    TooLarge,
    NotText,
    Unavailable,
}

impl Reject {
    fn response(self) -> Response {
        let (status, error) = match self {
            Self::BadPath => (
                StatusCode::BAD_REQUEST,
                "provide a non-empty source file path",
            ),
            Self::BadLine => (
                StatusCode::BAD_REQUEST,
                "line must identify an existing positive 1-based line",
            ),
            Self::Forbidden => (
                StatusCode::FORBIDDEN,
                "source path is not permitted for this session",
            ),
            Self::Missing => (
                StatusCode::NOT_FOUND,
                "source file or session was not found",
            ),
            Self::Ambiguous => (
                StatusCode::CONFLICT,
                "multiple tracked files have that name; use a path from the working directory",
            ),
            Self::TooLarge => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "source file exceeds the 1 MiB preview limit",
            ),
            Self::NotText => (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "source preview requires a regular UTF-8 text file",
            ),
            Self::Unavailable => (
                StatusCode::SERVICE_UNAVAILABLE,
                "session source preview is unavailable",
            ),
        };
        (status, Json(serde_json::json!({"error": error}))).into_response()
    }
}

fn private_response(mut response: Response) -> Response {
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-store"),
    );
    response.headers_mut().insert(
        axum::http::header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    response
}

/// Read the current file using a snapshot of the session's cwd and grants.
pub(super) async fn get_session_file_preview(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    query: Result<Query<SourceQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return private_response(error.into_response());
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return private_response(Reject::BadPath.response());
    }
    let Ok(Query(query)) = query else {
        return private_response(Reject::BadPath.response());
    };
    let line = match query.line.as_deref() {
        None => None,
        Some(raw) => match raw.parse::<usize>() {
            Ok(line) if line > 0 && raw.bytes().all(|byte| byte.is_ascii_digit()) => Some(line),
            _ => return private_response(Reject::BadLine.response()),
        },
    };
    let result = tokio::task::spawn_blocking(move || {
        let scope = SourceScope::new(&state, &id)?;
        scope.preview(&query.path, line)
    })
    .await;
    private_response(match result {
        Ok(Ok(preview)) => Json(preview).into_response(),
        Ok(Err(error)) => error.response(),
        Err(_) => Reject::Unavailable.response(),
    })
}

pub(super) async fn resolve_session_file_references(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(paths): Json<Vec<String>>,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return private_response(error.into_response());
    }
    if SessionStore::validate_session_id(&id).is_err()
        || !(1..=MAX_CHECK_PATHS).contains(&paths.len())
    {
        return private_response(Reject::BadPath.response());
    }
    let result = tokio::task::spawn_blocking(move || {
        let scope = SourceScope::new(&state, &id)?;
        let mut tracked = None;
        let resolved = paths
            .iter()
            .map(|path| {
                let (path, _) = scope.open_reference(path, &mut tracked).ok()?;
                path.into_os_string().into_string().ok()
            })
            .collect::<Vec<_>>();
        Ok::<_, Reject>(resolved)
    })
    .await;
    private_response(match result {
        Ok(Ok(resolved)) => Json(resolved).into_response(),
        Ok(Err(error)) => error.response(),
        Err(_) => Reject::Unavailable.response(),
    })
}

struct SourceScope {
    cwd: PathBuf,
    roots: Vec<PathBuf>,
    private: Vec<PathBuf>,
    sidecar_dir: PathBuf,
}

impl SourceScope {
    fn new(state: &ServeState, id: &str) -> Result<Self, Reject> {
        let store = SessionStore::new(&state.history_file);
        match store.session_exists(id) {
            Ok(true) => {}
            Ok(false) => return Err(Reject::Missing),
            Err(_) => return Err(Reject::Unavailable),
        }
        let recorded = store
            .read_session_cwd(id)
            .map_err(|_| Reject::Unavailable)?;
        let served = state
            .cwds
            .lock()
            .map_err(|_| Reject::Unavailable)?
            .get(id)
            .map(|entry| entry.current.clone());
        // Resolve the selected cwd once so a concurrent /cd cannot change it.
        let cwd = match served.or(recorded) {
            Some(path) if path.is_absolute() => path,
            Some(_) => return Err(Reject::Unavailable),
            None => std::env::current_dir().map_err(|_| Reject::Unavailable)?,
        }
        .canonicalize()
        .map_err(|_| Reject::Unavailable)?;
        if !cwd.is_dir() {
            return Err(Reject::Unavailable);
        }
        let config = store
            .read_session_serve_config(id)
            .map_err(|_| Reject::Unavailable)?;
        let (grants, _) = crate::ai::write_roots::available_roots(
            state
                .default_add_dirs
                .iter()
                .chain(&config.additional_write_roots),
        );
        let mut roots = vec![cwd.clone()];
        for root in grants {
            if let Ok(root) = root.canonicalize()
                && !roots.contains(&root)
            {
                roots.push(root);
            }
        }
        let history = std::path::absolute(&state.history_file).map_err(|_| Reject::Unavailable)?;
        let sidecar_dir = history.parent().ok_or(Reject::Unavailable)?.to_path_buf();
        let mut scope = Self {
            cwd,
            roots,
            private: Vec::new(),
            sidecar_dir: sidecar_dir.canonicalize().unwrap_or(sidecar_dir),
        };
        scope.protect(store.sessions_root())?;
        scope.protect(&history)?;
        for suffix in ["-journal", "-shm", "-wal"] {
            let mut sibling = history.as_os_str().to_os_string();
            sibling.push(suffix);
            scope.protect(FsPath::new(&sibling))?;
        }
        scope.protect(&std::env::temp_dir().join(".agent_tmp"))?;
        scope.protect(&super::ctl::state_dir().map_err(|_| Reject::Unavailable)?)?;
        Ok(scope)
    }

    fn protect(&mut self, path: &FsPath) -> Result<(), Reject> {
        let absolute = std::path::absolute(path).map_err(|_| Reject::Unavailable)?;
        if let Ok(canonical) = absolute.canonicalize() {
            self.private.push(canonical);
        }
        self.private.push(absolute);
        Ok(())
    }

    fn allowed(&self, path: &FsPath) -> bool {
        !self.private.iter().any(|private| path.starts_with(private))
            && !path.components().any(|part| {
                let name = part.as_os_str().as_bytes();
                name.eq_ignore_ascii_case(b".git")
                    || name.eq_ignore_ascii_case(b".agent_tmp")
                    || name.starts_with(b".a-serve-changes-")
            })
            && !(path.parent() == Some(&self.sidecar_dir)
                && path.file_name().is_some_and(|name| {
                    [b"serve-cwds.json".as_slice(), b"serve-groups.json"]
                        .iter()
                        .any(|prefix| {
                            name.as_bytes()
                                .strip_prefix(*prefix)
                                .is_some_and(|tail| tail.is_empty() || tail.starts_with(b".tmp"))
                        })
                }))
    }

    fn open_reference(
        &self,
        raw: &str,
        tracked: &mut Option<Vec<u8>>,
    ) -> Result<(PathBuf, File), Reject> {
        if raw.trim().is_empty() || raw.len() > MAX_PATH_BYTES || raw.contains('\0') {
            return Err(Reject::BadPath);
        }
        let path = FsPath::new(raw);
        if path
            .components()
            .any(|part| matches!(part, Component::ParentDir | Component::Prefix(_)))
        {
            return Err(Reject::Forbidden);
        }
        // Normalize only harmless dot/separator components, never follow a link.
        let path: PathBuf = path
            .components()
            .filter(|part| !matches!(part, Component::CurDir))
            .collect();
        let absolute = if path.is_absolute() {
            path
        } else {
            self.cwd.join(path)
        };
        match self.open_confined(&absolute) {
            Err(Reject::Missing) if !raw.contains('/') => {
                self.open_basename(raw.as_bytes(), tracked)
            }
            result => result.map(|file| (absolute, file)),
        }
    }

    fn open_basename(
        &self,
        name: &[u8],
        tracked: &mut Option<Vec<u8>>,
    ) -> Result<(PathBuf, File), Reject> {
        let paths = tracked.get_or_insert_with(|| {
            open_directory(&self.cwd)
                .ok()
                .and_then(super::changes::tracked_source_paths)
                .unwrap_or_default()
        });
        let mut found = None;
        for path in paths.split(|byte| *byte == 0) {
            let relative = FsPath::new(OsStr::from_bytes(path));
            if relative.file_name().map(OsStrExt::as_bytes) != Some(name)
                || !relative
                    .components()
                    .all(|part| matches!(part, Component::Normal(_)))
            {
                continue;
            }
            let absolute = self.cwd.join(relative);
            if !self.allowed(&absolute) {
                continue;
            }
            let file = match self.open_confined(&absolute) {
                Ok(file) => file,
                Err(Reject::Missing) => continue,
                Err(error) => return Err(error),
            };
            if found.is_some() {
                return Err(Reject::Ambiguous);
            }
            found = Some((absolute, file));
        }
        found.ok_or(Reject::Missing)
    }

    fn open_confined(&self, absolute: &FsPath) -> Result<File, Reject> {
        if !self.allowed(absolute) {
            return Err(Reject::Forbidden);
        }
        let root = self
            .roots
            .iter()
            .filter(|root| absolute.starts_with(root))
            .max_by_key(|root| root.components().count())
            .ok_or(Reject::Forbidden)?;
        let relative = absolute.strip_prefix(root).map_err(|_| Reject::Forbidden)?;
        if relative.as_os_str().is_empty() {
            return Err(Reject::NotText);
        }
        let directory = open_directory(root).map_err(classify_io)?;
        open_source(&directory, relative)
    }

    fn preview(&self, raw: &str, line: Option<usize>) -> Result<SourcePreview, Reject> {
        let (absolute, mut file) = self.open_reference(raw, &mut None)?;
        let mut bytes = Vec::new();
        // The read remains bounded even if the file grows after fstat.
        (&mut file)
            .take(MAX_SOURCE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(classify_io)?;
        if bytes.len() as u64 > MAX_SOURCE_BYTES {
            return Err(Reject::TooLarge);
        }
        let content = String::from_utf8(bytes).map_err(|_| Reject::NotText)?;
        if content
            .chars()
            .any(|ch| ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
        {
            return Err(Reject::NotText);
        }
        excerpt(absolute, &content, line)
    }
}

fn excerpt(path: PathBuf, text: &str, line: Option<usize>) -> Result<SourcePreview, Reject> {
    let total = text.split_inclusive('\n').count().max(1);
    if line.is_some_and(|line| line == 0 || line > total) {
        return Err(Reject::BadLine);
    }
    let (begin, end) = match line {
        Some(line) => (
            line.saturating_sub(CONTEXT_LINES + 1),
            line.saturating_add(CONTEXT_LINES).min(total),
        ),
        None => (0, DEFAULT_LINES.min(total)),
    };
    Ok(SourcePreview {
        path: path
            .into_os_string()
            .into_string()
            .map_err(|_| Reject::BadPath)?,
        content: text
            .split_inclusive('\n')
            .skip(begin)
            .take(end - begin)
            .collect(),
        start_line: begin + 1,
        truncated: begin > 0 || end < total,
    })
}

fn classify_io(error: io::Error) -> Reject {
    match error.raw_os_error() {
        Some(libc::ENOENT) => Reject::Missing,
        Some(libc::ELOOP | libc::ENOTDIR | libc::EACCES | libc::EPERM) => Reject::Forbidden,
        _ => Reject::Unavailable,
    }
}

fn open_directory(path: &FsPath) -> io::Result<File> {
    let mut directory = File::open("/")?;
    for part in path.components().skip(1) {
        directory = open_at(
            &directory,
            &CString::new(part.as_os_str().as_bytes())?,
            libc::O_DIRECTORY,
        )?;
    }
    Ok(directory)
}

fn open_at(directory: &File, name: &CStr, flags: libc::c_int) -> io::Result<File> {
    // SAFETY: the borrowed fd and NUL-terminated name stay live for openat.
    let fd = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK | flags,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful openat transfers sole ownership of this descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn open_source(base: &File, relative: &FsPath) -> Result<File, Reject> {
    let mut directory = base.try_clone().map_err(classify_io)?;
    let mut parts = relative.components().peekable();
    while let Some(part) = parts.next() {
        if !matches!(part, Component::Normal(_)) {
            return Err(Reject::Forbidden);
        }
        let name = CString::new(part.as_os_str().as_bytes()).map_err(|_| Reject::BadPath)?;
        if parts.peek().is_some() {
            directory = open_at(&directory, &name, libc::O_DIRECTORY).map_err(classify_io)?;
            continue;
        }
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: the fd/name stay live and stat points to writable storage.
        if unsafe {
            libc::fstatat(
                directory.as_raw_fd(),
                name.as_ptr(),
                stat.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            return Err(classify_io(io::Error::last_os_error()));
        }
        // SAFETY: fstatat succeeded and initialized stat.
        let stat = unsafe { stat.assume_init() };
        if stat.st_mode & libc::S_IFMT == libc::S_IFLNK {
            return Err(Reject::Forbidden);
        }
        if stat.st_mode & libc::S_IFMT != libc::S_IFREG {
            return Err(Reject::NotText);
        }
        // Hard links could alias private storage despite lexical containment.
        if stat.st_nlink != 1 {
            return Err(Reject::Forbidden);
        }
        let file = open_at(&directory, &name, 0).map_err(classify_io)?;
        let metadata = file.metadata().map_err(classify_io)?;
        #[allow(clippy::unnecessary_cast)]
        if !metadata.is_file()
            || metadata.nlink() != 1
            || metadata.dev() != stat.st_dev as u64
            || metadata.ino() != stat.st_ino as u64
        {
            return Err(Reject::Forbidden);
        }
        if metadata.len() > MAX_SOURCE_BYTES {
            return Err(Reject::TooLarge);
        }
        return Ok(file);
    }
    Err(Reject::NotText)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::FromRequestParts;

    struct Fixture {
        root: PathBuf,
        cwd: PathBuf,
        grant: PathBuf,
        state: ServeState,
    }

    impl Fixture {
        fn new() -> Self {
            let root =
                std::env::temp_dir().join(format!("a-source-preview-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(root.join("cwd")).unwrap();
            std::fs::create_dir_all(root.join("grant")).unwrap();
            let root = root.canonicalize().unwrap();
            let state = ServeState {
                history_file: root.join("history.sqlite"),
                token: "preview-test".into(),
                default_add_dirs: Default::default(),
                cwds: Default::default(),
                groups: Default::default(),
                locks: Default::default(),
                open_sessions: Default::default(),
                active_turns: Default::default(),
                active_turns_file: None,
                adopted_turns: Default::default(),
                confirms: Default::default(),
                events: Default::default(),
            };
            let fixture = Self {
                cwd: root.join("cwd"),
                grant: root.join("grant"),
                root,
                state,
            };
            fixture.config(&[]);
            run_session_cd(
                &fixture.state,
                "preview",
                &format!("/cd {}", fixture.cwd.display()),
            )
            .unwrap();
            fixture
        }

        fn config(&self, roots: &[PathBuf]) {
            SessionStore::new(&self.state.history_file)
                .write_session_serve_config(
                    "preview",
                    &SessionServeConfig {
                        additional_write_roots: roots.to_vec(),
                        ..Default::default()
                    },
                )
                .unwrap();
        }

        async fn call(&self, id: &str, query: &str, token: Option<&str>) -> Response {
            let (mut parts, _) = axum::http::Request::builder()
                .uri(format!("/sessions/{id}/file-preview?{query}"))
                .body(())
                .unwrap()
                .into_parts();
            if let Some(token) = token {
                parts.headers.insert(
                    axum::http::header::AUTHORIZATION,
                    HeaderValue::from_str(token).unwrap(),
                );
            }
            let query = Query::<SourceQuery>::from_request_parts(&mut parts, &self.state).await;
            get_session_file_preview(
                State(self.state.clone()),
                parts.headers,
                Path(id.into()),
                query,
            )
            .await
        }

        fn scope(&self) -> SourceScope {
            SourceScope::new(&self.state, "preview").unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    async fn json(response: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), 8 * MAX_SOURCE_BYTES as usize)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn file_preview_returns_while_turn_holds_session_lock() {
        let fixture = Fixture::new();
        std::fs::write(fixture.cwd.join("main.rs"), "fn main() {}\n").unwrap();
        let lock = session_lock(&fixture.state, "preview").await;
        let _turn_guard = lock.lock().await;

        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            fixture.call(
                "preview",
                "path=main.rs&line=1",
                Some("Bearer preview-test"),
            ),
        )
        .await
        .expect("file preview should return before the turn releases the session lock");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json(response).await["content"], "fn main() {}\n");
    }

    #[tokio::test]
    async fn file_preview_resolves_existing_citations_without_guessing_between_tracked_matches() {
        let fixture = Fixture::new();
        for dir in ["package", "other"] {
            std::fs::create_dir(fixture.cwd.join(dir)).unwrap();
            std::fs::write(fixture.cwd.join(dir).join("duplicate.py"), "value = 1\n").unwrap();
        }
        let settings = fixture.cwd.join("package/settings.py");
        std::fs::write(&settings, "configured = True\n").unwrap();
        std::fs::write(fixture.cwd.join("root.py"), "untracked = True\n").unwrap();
        for args in [&["init", "-q"][..], &["add", "--", "package", "other"]] {
            let output = std::process::Command::new("git")
                .current_dir(&fixture.cwd)
                .args(args)
                .output()
                .unwrap();
            assert!(output.status.success(), "{:?}", output);
        }
        let lock = session_lock(&fixture.state, "preview").await;
        let _turn_guard = lock.lock().await;
        let paths = [
            "settings.py",
            "package/settings.py",
            "./settings.py",
            "duplicate.py",
            "root.py",
            "missing.py",
            "../grant/extra.rs",
        ]
        .map(str::to_owned)
        .to_vec();
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::AUTHORIZATION,
            HeaderValue::from_static("Bearer preview-test"),
        );
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            resolve_session_file_references(
                State(fixture.state.clone()),
                headers,
                Path("preview".into()),
                Json(paths),
            ),
        )
        .await
        .expect("reference validation should return while the turn holds the session lock");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json(response).await,
            serde_json::json!([
                settings,
                settings,
                null,
                null,
                fixture.cwd.join("root.py"),
                null,
                null
            ]),
        );
        let scope = fixture.scope();
        assert_eq!(
            scope.preview("settings.py", Some(1)).unwrap().path,
            settings.to_str().unwrap()
        );
        assert_eq!(
            scope.preview("duplicate.py", None).unwrap_err(),
            Reject::Ambiguous
        );
    }

    #[tokio::test]
    async fn file_preview_auth_session_and_json_contract() {
        let fixture = Fixture::new();
        let source = fixture.cwd.join("main.rs");
        std::fs::write(&source, "fn main() {}\n").unwrap();
        for token in [None, Some("Bearer wrong")] {
            let response = fixture.call("preview", "path=main.rs", token).await;
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            assert_eq!(
                response.headers()[axum::http::header::CACHE_CONTROL],
                "private, no-store"
            );
        }
        let response = fixture
            .call(
                "preview",
                "path=.%2Fmain.rs&line=1",
                Some("Bearer preview-test"),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[axum::http::header::CONTENT_TYPE],
            "application/json"
        );
        assert_eq!(
            response.headers()[axum::http::header::CACHE_CONTROL],
            "private, no-store"
        );
        assert_eq!(
            response.headers()[axum::http::header::X_CONTENT_TYPE_OPTIONS],
            "nosniff"
        );
        assert_eq!(
            json(response).await,
            serde_json::json!({
                "path": source.to_str().unwrap(), "content": "fn main() {}\n", "start_line": 1, "truncated": false,
            })
        );
        let response = fixture
            .call("missing", "path=main.rs", Some("Bearer preview-test"))
            .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let response = fixture
            .call("bad-id!", "path=main.rs", Some("Bearer preview-test"))
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        for query in [
            "",
            "path=",
            "path=%00",
            "path=main.rs&line=0",
            "path=main.rs&line=-1",
            "path=main.rs&line=abc",
            "path=main.rs&line=",
            "path=main.rs&line=2",
            "path=main.rs&line=9999999999999999999999999999999999",
        ] {
            let response = fixture
                .call("preview", query, Some("Bearer preview-test"))
                .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{query}");
        }
        let response = fixture.call("preview", "", None).await;
        assert_eq!(
            response.status(),
            StatusCode::UNAUTHORIZED,
            "auth precedes malformed query errors"
        );
    }

    #[tokio::test]
    async fn file_preview_cwd_grants_and_no_assets_fallback() {
        let fixture = Fixture::new();
        std::fs::write(fixture.cwd.join("local.rs"), "local").unwrap();
        std::fs::write(fixture.grant.join("extra.rs"), "extra").unwrap();
        let scope = fixture.scope();
        assert_eq!(scope.preview("local.rs", None).unwrap().content, "local");
        assert_eq!(
            scope
                .preview(fixture.grant.join("extra.rs").to_str().unwrap(), None)
                .unwrap_err(),
            Reject::Forbidden
        );
        fixture.config(std::slice::from_ref(&fixture.grant));
        let scope = fixture.scope();
        assert_eq!(
            scope
                .preview(fixture.grant.join("extra.rs").to_str().unwrap(), None)
                .unwrap()
                .content,
            "extra"
        );
        assert_eq!(
            scope.preview("extra.rs", None).unwrap_err(),
            Reject::Missing,
            "relative paths use only cwd"
        );
        // Config snapshots merge grants; revocation uses the directory-grant owner.
        let (_, removed) = SessionStore::new(&fixture.state.history_file)
            .remove_session_write_root("preview", &fixture.grant)
            .unwrap();
        assert!(removed);
        fixture.config(&[]);
        assert_eq!(
            fixture
                .scope()
                .preview(fixture.grant.join("extra.rs").to_str().unwrap(), None)
                .unwrap_err(),
            Reject::Forbidden
        );
        let mut state = fixture.state.clone();
        state.default_add_dirs = vec![fixture.grant.clone()].into();
        assert_eq!(
            SourceScope::new(&state, "preview")
                .unwrap()
                .preview(fixture.grant.join("extra.rs").to_str().unwrap(), None)
                .unwrap()
                .content,
            "extra"
        );
        let store = SessionStore::new(&fixture.state.history_file);
        let assets = store.session_assets_dir("preview");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(assets.join("attachment.rs"), "private attachment").unwrap();
        assert_eq!(
            scope.preview("attachment.rs", None).unwrap_err(),
            Reject::Missing
        );
        assert_eq!(
            scope
                .preview(assets.join("attachment.rs").to_str().unwrap(), None)
                .unwrap_err(),
            Reject::Forbidden
        );
        let response = fixture
            .call(
                "preview",
                &format!(
                    "path={}&root={}&asset=true",
                    fixture.grant.join("extra.rs").display(),
                    fixture.grant.display()
                ),
                Some("Bearer preview-test"),
            )
            .await;
        assert_eq!(
            response.status(),
            StatusCode::FORBIDDEN,
            "request fields never grant roots"
        );
        run_session_cd(
            &fixture.state,
            "preview",
            &format!("/cd {}", fixture.grant.display()),
        )
        .unwrap();
        assert_eq!(
            fixture.scope().preview("extra.rs", None).unwrap().content,
            "extra"
        );
        assert_eq!(
            fixture.scope().preview("local.rs", None).unwrap_err(),
            Reject::Missing
        );
        std::fs::rename(&fixture.grant, fixture.root.join("moved-grant")).unwrap();
        let response = fixture
            .call("preview", "path=extra.rs", Some("Bearer preview-test"))
            .await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "missing cwd never broadens access"
        );
    }

    #[test]
    fn file_preview_rejects_traversal_links_and_special_files() {
        use std::os::unix::fs::symlink;
        let fixture = Fixture::new();
        std::fs::write(fixture.cwd.join("main.rs"), "safe").unwrap();
        std::fs::write(fixture.grant.join("outside.rs"), "outside").unwrap();
        symlink(
            fixture.cwd.join("main.rs"),
            fixture.cwd.join("local-link.rs"),
        )
        .unwrap();
        symlink(&fixture.grant, fixture.cwd.join("dir-link")).unwrap();
        std::fs::hard_link(
            fixture.grant.join("outside.rs"),
            fixture.cwd.join("hard-link.rs"),
        )
        .unwrap();
        let scope = fixture.scope();
        for path in [
            "../grant/outside.rs",
            "sub/../../grant/outside.rs",
            "local-link.rs",
            "dir-link/outside.rs",
            "hard-link.rs",
        ] {
            assert_eq!(
                scope.preview(path, None).unwrap_err(),
                Reject::Forbidden,
                "{path}"
            );
        }
        assert_eq!(
            scope.preview("missing.rs", None).unwrap_err(),
            Reject::Missing
        );
        assert_eq!(scope.preview(".", None).unwrap_err(), Reject::NotText);
        let fifo = CString::new(fixture.cwd.join("fifo").as_os_str().as_bytes()).unwrap();
        // SAFETY: the NUL-terminated path stays live; the FIFO is fixture-owned.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        let _socket = std::os::unix::net::UnixListener::bind(fixture.cwd.join("socket")).unwrap();
        for path in ["fifo", "socket"] {
            assert_eq!(
                scope.preview(path, None).unwrap_err(),
                Reject::NotText,
                "{path}"
            );
        }
        let pinned = open_directory(&fixture.cwd).unwrap();
        std::fs::rename(&fixture.cwd, fixture.root.join("moved-cwd")).unwrap();
        symlink(&fixture.grant, &fixture.cwd).unwrap();
        let mut source = open_source(&pinned, FsPath::new("main.rs")).unwrap();
        let mut text = String::new();
        source.read_to_string(&mut text).unwrap();
        assert_eq!(
            text, "safe",
            "descriptor read cannot follow a replaced root"
        );
        assert_eq!(
            scope.preview("main.rs", None).unwrap_err(),
            Reject::Forbidden
        );
    }

    #[test]
    fn file_preview_excludes_private_storage_git_and_sidecars() {
        let fixture = Fixture::new();
        fixture.config(std::slice::from_ref(&fixture.root));
        let scope = fixture.scope();
        let store = SessionStore::new(&fixture.state.history_file);
        for path in [
            store.session_history_file("preview"),
            fixture.state.history_file.clone(),
            fixture.root.join("history.sqlite-wal"),
            fixture.root.join("history.sqlite-shm"),
            fixture.root.join("history.sqlite-journal"),
            fixture.root.join("serve-cwds.json"),
            fixture.root.join("serve-groups.json.tmp-1"),
            fixture.cwd.join(".git/config"),
            fixture.cwd.join(".GIT/HEAD"),
            fixture.cwd.join(".agent_tmp/secret"),
            fixture.cwd.join(".a-serve-changes-test/secret"),
        ] {
            assert_eq!(
                scope.preview(path.to_str().unwrap(), None).unwrap_err(),
                Reject::Forbidden,
                "{}",
                path.display()
            );
        }
        let state_dir = std::path::absolute(super::super::ctl::state_dir().unwrap()).unwrap();
        assert!(!scope.allowed(&state_dir.join("serve.pid")));
        assert!(!scope.allowed(
            &std::path::absolute(std::env::temp_dir().join(".agent_tmp/secret")).unwrap()
        ));
    }

    #[test]
    fn file_preview_size_utf8_and_line_windows() {
        let fixture = Fixture::new();
        let scope = fixture.scope();
        for (name, bytes) in [
            ("invalid.rs", vec![0xff]),
            ("binary.rs", b"abc\0def".to_vec()),
            ("control.rs", b"abc\x01def".to_vec()),
        ] {
            std::fs::write(fixture.cwd.join(name), bytes).unwrap();
            assert_eq!(scope.preview(name, None).unwrap_err(), Reject::NotText);
        }
        let large = File::create(fixture.cwd.join("large.rs")).unwrap();
        large.set_len(MAX_SOURCE_BYTES + 1).unwrap();
        assert_eq!(
            scope.preview("large.rs", None).unwrap_err(),
            Reject::TooLarge
        );
        std::fs::write(
            fixture.cwd.join("limit.rs"),
            vec![b'x'; MAX_SOURCE_BYTES as usize],
        )
        .unwrap();
        assert_eq!(
            scope.preview("limit.rs", None).unwrap().content.len(),
            MAX_SOURCE_BYTES as usize
        );
        std::fs::write(fixture.cwd.join("empty.rs"), "").unwrap();
        let empty = scope.preview("empty.rs", Some(1)).unwrap();
        assert_eq!(empty.content, "");
        assert_eq!(empty.start_line, 1);
        assert!(!empty.truncated);
        let lines: String = (1..=500)
            .map(|line| format!("line {line}: 界🙂\r\n"))
            .collect();
        std::fs::write(fixture.cwd.join("lines.rs"), &lines).unwrap();
        let first = scope.preview("lines.rs", None).unwrap();
        assert_eq!(first.start_line, 1);
        assert_eq!(
            first.content,
            lines.split_inclusive('\n').take(200).collect::<String>()
        );
        assert!(first.truncated);
        let center = scope.preview("lines.rs", Some(250)).unwrap();
        assert_eq!(center.start_line, 150);
        assert_eq!(
            center.content,
            lines
                .split_inclusive('\n')
                .skip(149)
                .take(201)
                .collect::<String>()
        );
        assert!(center.truncated);
        let last = scope.preview("lines.rs", Some(500)).unwrap();
        assert_eq!(last.start_line, 400);
        assert_eq!(last.content.lines().count(), 101);
        assert!(last.truncated);
        assert_eq!(
            scope.preview("lines.rs", Some(501)).unwrap_err(),
            Reject::BadLine
        );
    }
}
