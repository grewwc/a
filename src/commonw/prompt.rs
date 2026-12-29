use std::{
    io::{IsTerminal, Write},
    sync::{
        Mutex, MutexGuard, TryLockError,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

static STDIN_OWNER: Mutex<()> = Mutex::new(());
static FOREGROUND_STDIN_REQUESTS: AtomicUsize = AtomicUsize::new(0);

/// Upper bound for the foreground stdin-lease handshake. The background
/// side-note listener normally yields within one poll interval (~50ms); if it
/// is wedged in a blocking read, the UI must still come back instead of
/// hanging forever before the input box is drawn.
const FOREGROUND_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(10);
/// Sleep between lease polls while waiting for the background listener.
const FOREGROUND_ACQUIRE_POLL: Duration = Duration::from_millis(20);

/// In-process exclusive lease on stdin / termios. A foreground confirmation first publishes a preemption request, then waits for the background listener to hand the lease back.
#[doc(hidden)]
pub struct StdinOwnerGuard {
    /// `None` only on the degraded path: the handshake timed out and the
    /// foreground proceeds without the lease so the UI stays reachable.
    owner: Option<MutexGuard<'static, ()>>,
    foreground: bool,
}

impl Drop for StdinOwnerGuard {
    fn drop(&mut self) {
        // stdin must be released before withdrawing the preemption request; otherwise the background listener may restore cbreak first
        // and race with the not-yet-exited foreground prompt over termios.
        self.owner.take();
        if self.foreground {
            FOREGROUND_STDIN_REQUESTS.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

fn lock_stdin_owner() -> MutexGuard<'static, ()> {
    STDIN_OWNER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[doc(hidden)]
pub fn foreground_stdin_requested() -> bool {
    FOREGROUND_STDIN_REQUESTS.load(Ordering::SeqCst) != 0
}

/// Foreground interactions must call this before printing the prompt or reading
/// stdin. Publishing the preemption flag makes the streaming side-note listener
/// stop poll/read, restore termios, and release its stdin lease. The handshake
/// is bounded by [`FOREGROUND_ACQUIRE_TIMEOUT`]: on timeout the foreground
/// proceeds without the lease (degraded: a wedged listener may briefly race
/// for input, but it exits on its next read and releases the lease then) so a
/// stuck background reader can never wedge the UI forever.
#[doc(hidden)]
pub fn acquire_foreground_stdin() -> StdinOwnerGuard {
    acquire_foreground_stdin_with_timeout(FOREGROUND_ACQUIRE_TIMEOUT)
}

/// Same as [`acquire_foreground_stdin`] with an explicit handshake bound.
/// Exposed so tests can pin the degraded path without waiting out the
/// production timeout.
#[doc(hidden)]
pub fn acquire_foreground_stdin_with_timeout(timeout: Duration) -> StdinOwnerGuard {
    acquire_foreground_stdin_inner(timeout, None).expect("a non-cancellable stdin lease")
}

/// Preempt the background listener for a redraw, yielding to other foreground requests.
#[doc(hidden)]
pub fn acquire_foreground_stdin_without_queueing() -> Option<StdinOwnerGuard> {
    acquire_foreground_stdin_inner(
        FOREGROUND_ACQUIRE_TIMEOUT,
        Some(&|| FOREGROUND_STDIN_REQUESTS.load(Ordering::SeqCst) > 1),
    )
}

fn acquire_foreground_stdin_inner(
    timeout: Duration,
    cancelled: Option<&dyn Fn() -> bool>,
) -> Option<StdinOwnerGuard> {
    FOREGROUND_STDIN_REQUESTS.fetch_add(1, Ordering::SeqCst);
    let mut guard = StdinOwnerGuard {
        owner: None,
        foreground: true,
    };
    let deadline = Instant::now() + timeout;
    loop {
        if cancelled.is_some_and(|cancelled| cancelled()) {
            return None;
        }
        guard.owner = Some(match STDIN_OWNER.try_lock() {
            Ok(owner) => owner,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    if cancelled.is_some() {
                        return None;
                    }
                    eprintln!(
                        "[Warning] stdin lease still held by the background listener after {:?}; proceeding without exclusive stdin. Input may interleave until the listener yields; press Enter if keys seem eaten.",
                        timeout
                    );
                    return Some(guard);
                }
                thread::sleep(FOREGROUND_ACQUIRE_POLL);
                continue;
            }
        });
        return Some(guard);
    }
}

/// Background lease for the streaming side-note listener. If a foreground interaction request is already pending, it does not take over stdin.
#[doc(hidden)]
pub fn acquire_background_stdin() -> Option<StdinOwnerGuard> {
    if foreground_stdin_requested() {
        return None;
    }
    let owner = lock_stdin_owner();
    if foreground_stdin_requested() {
        return None;
    }
    Some(StdinOwnerGuard {
        owner: Some(owner),
        foreground: false,
    })
}

pub fn read_line(prompt: &str) -> String {
    if !prompt.is_empty() {
        print!("{prompt}");
        let _ = std::io::stdout().flush();
    }
    let mut buf = String::new();
    std::io::stdin().read_line(&mut buf).ok();
    buf.trim_end_matches(['\n', '\r']).to_string()
}

pub fn prompt_yes_or_no(prompt: &str) -> bool {
    loop {
        let s = read_line(prompt);
        match s.trim().to_lowercase().as_str() {
            "y" | "yes" => return true,
            "n" | "no" => return false,
            _ => {}
        }
    }
}

/// High-risk operation confirmation: the prompt text is shown in red and the color is reset immediately after the prompt is printed.
pub fn prompt_yes_or_no_danger(prompt: &str) -> Option<bool> {
    // \x1b[31m red, \x1b[0m reset; the color is reset right after printing inside the prompt and does not affect later output.
    prompt_yes_or_no_interruptible(&format!("\x1b[31m{prompt}\x1b[0m"))
}

pub fn prompt_yes_or_no_interruptible(prompt: &str) -> Option<bool> {
    prompt_confirmation(prompt, None)
}

/// Ask on the terminal until the user answers or the caller cancels the prompt.
pub fn prompt_yes_or_no_with_cancellation(
    prompt: &str,
    cancelled: impl Fn() -> bool,
) -> Option<bool> {
    prompt_confirmation(prompt, Some(&cancelled))
}

/// Read a confirmation while another thread continues writing terminal output.
#[cfg(unix)]
pub fn prompt_yes_or_no_while_streaming(
    prompt: &str,
    cancelled: impl Fn() -> bool,
) -> Option<bool> {
    let _stdin_owner =
        acquire_foreground_stdin_inner(FOREGROUND_ACQUIRE_TIMEOUT, Some(&cancelled))?;
    let _mode = ConfirmationInputMode::enter()?;
    if cancelled() {
        return None;
    }
    {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{prompt}").ok()?;
        out.flush().ok()?;
    }
    read_cancellable_key(libc::STDIN_FILENO, &cancelled)
}

#[cfg(not(unix))]
pub fn prompt_yes_or_no_while_streaming(
    prompt: &str,
    cancelled: impl Fn() -> bool,
) -> Option<bool> {
    prompt_yes_or_no_with_cancellation(&format!("{prompt}\r\n"), cancelled)
}

#[cfg(unix)]
struct ConfirmationInputMode(libc::termios);

#[cfg(unix)]
impl ConfirmationInputMode {
    fn enter() -> Option<Self> {
        // SAFETY: the caller holds the stdin lease and owns all termios changes.
        unsafe {
            let mut original = std::mem::zeroed();
            if libc::tcgetattr(libc::STDIN_FILENO, &mut original) != 0 {
                return None;
            }
            let mut input = original;
            libc::cfmakeraw(&mut input);
            input.c_oflag = original.c_oflag;
            input.c_cc[libc::VMIN] = 1;
            input.c_cc[libc::VTIME] = 0;
            (libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &input) == 0)
                .then_some(Self(original))
        }
    }
}

#[cfg(unix)]
impl Drop for ConfirmationInputMode {
    fn drop(&mut self) {
        // SAFETY: the stdin lease remains held until this guard drops.
        unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &self.0) };
    }
}

fn prompt_confirmation(prompt: &str, cancelled: Option<&dyn Fn() -> bool>) -> Option<bool> {
    if !std::io::stdin().is_terminal() {
        return cancelled.is_none().then(|| prompt_yes_or_no(prompt));
    }

    // Wait for the side-note listener to restore termios and release stdin.
    let _stdin_owner = acquire_foreground_stdin_inner(FOREGROUND_ACQUIRE_TIMEOUT, cancelled)?;
    if cancelled.is_some_and(|cancelled| cancelled()) {
        return None;
    }

    use crossterm::{
        event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
        terminal::{disable_raw_mode, enable_raw_mode},
    };

    if cancelled.is_none() && !prompt.is_empty() {
        print!("{prompt}");
        let _ = std::io::stdout().flush();
    }
    if enable_raw_mode().is_err() {
        return cancelled.is_none().then(|| prompt_yes_or_no(prompt));
    }

    struct RawModeGuard;
    impl Drop for RawModeGuard {
        fn drop(&mut self) {
            let _ = disable_raw_mode();
        }
    }
    let _guard = RawModeGuard;

    #[cfg(unix)]
    if cancelled.is_some() {
        // SAFETY: The lease owns stdin and the file descriptor is a terminal.
        if unsafe { libc::tcflush(libc::STDIN_FILENO, libc::TCIFLUSH) } != 0 {
            return None;
        }
    }
    if cancelled.is_some() && !prompt.is_empty() {
        let mut out = std::io::stdout().lock();
        out.write_all(prompt.replace('\n', "\r\n").as_bytes())
            .ok()?;
        out.flush().ok()?;
    }

    let read_event = || loop {
        if let Some(cancelled) = cancelled {
            if cancelled() {
                return None;
            }
            match event::poll(Duration::from_millis(50)) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(_) => return None,
            }
        }
        let Event::Key(key) = event::read().ok()? else {
            continue;
        };
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            continue;
        }

        match (key.code, key.modifiers) {
            (KeyCode::Char('c' | 'd'), KeyModifiers::CONTROL) | (KeyCode::Esc, _) => return None,
            (KeyCode::Char(ch), _) => match ch.to_ascii_lowercase() {
                'y' => return Some(true),
                'n' => return Some(false),
                _ => {}
            },
            _ => {}
        }
    };
    #[cfg(unix)]
    let answer = match cancelled {
        Some(cancelled) => read_cancellable_key(libc::STDIN_FILENO, cancelled),
        None => read_event(),
    };
    #[cfg(not(unix))]
    let answer = read_event();
    let echo = match answer {
        Some(true) => "y",
        Some(false) => "n",
        None => "",
    };
    let _ = write!(std::io::stdout(), "{echo}\r\n");
    let _ = std::io::stdout().flush();
    answer
}

#[cfg(unix)]
fn read_cancellable_key(fd: std::os::fd::RawFd, cancelled: &dyn Fn() -> bool) -> Option<bool> {
    enum Escape {
        Plain,
        Pending,
        Sequence,
        Osc,
        OscEscape,
    }

    // Read one key at a time so EOF and hangup can cancel even in raw mode.
    // The poll interval also gives a bare Escape time to receive a key prefix.
    let mut input = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let mut escape = Escape::Plain;
    while !cancelled() {
        // SAFETY: poll receives one initialized descriptor and cannot outlive it.
        let ready = unsafe { libc::poll(&mut input, 1, 50) };
        if ready < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return None;
        }
        if input.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
            return None;
        }
        if ready == 0 && matches!(escape, Escape::Pending) {
            return None;
        }
        if input.revents & libc::POLLIN == 0 {
            continue;
        }
        let mut key = 0_u8;
        // SAFETY: stdin remains leased and read may write one byte to key.
        let count = unsafe { libc::read(input.fd, (&mut key as *mut u8).cast(), 1) };
        match count {
            0 => return None,
            1 => {
                escape = match (escape, key) {
                    (_, 3 | 4) => return None,
                    (Escape::Osc | Escape::OscEscape, b'\x07') | (Escape::OscEscape, b'\\') => {
                        Escape::Plain
                    }
                    (Escape::Osc | Escape::OscEscape, b'\x1b') => Escape::OscEscape,
                    (Escape::Osc | Escape::OscEscape, _) => Escape::Osc,
                    (_, b'\x1b') => Escape::Pending,
                    (Escape::Pending, b']') => Escape::Osc,
                    // CSI and SS3 can span multiple reads. Consume through their final byte.
                    (Escape::Pending, b'[' | b'O' | 0x20..=0x2f) => Escape::Sequence,
                    (Escape::Sequence, 0x40..=0x7e) => Escape::Plain,
                    (Escape::Sequence, _) => Escape::Sequence,
                    (Escape::Plain, b'y' | b'Y') => return Some(true),
                    (Escape::Plain, b'n' | b'N') => return Some(false),
                    _ => Escape::Plain,
                };
            }
            _ => match std::io::Error::last_os_error().kind() {
                std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock => {}
                _ => return None,
            },
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    /// Serializes the lease tests: they share the process-global stdin lease
    /// and request counter, so parallel execution would flake on interleavings.
    static TEST_LEASE_SERIAL: Mutex<()> = Mutex::new(());

    #[cfg(unix)]
    fn confirmation_input(bytes: &[u8]) -> Option<bool> {
        use std::os::{fd::AsRawFd, unix::net::UnixStream};

        let (input, mut terminal) = UnixStream::pair().unwrap();
        terminal.write_all(bytes).unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        read_cancellable_key(input.as_raw_fd(), &|| Instant::now() > deadline)
    }

    #[cfg(unix)]
    #[test]
    fn cancellable_confirmation_ignores_osc_payload_until_bel_or_st() {
        assert_eq!(confirmation_input(b"\x1b]0;yes or no\x07n"), Some(false));
        assert_eq!(
            confirmation_input(b"\x1b]8;;no then yes\x1b\\Y"),
            Some(true)
        );
    }

    #[cfg(unix)]
    #[test]
    fn cancellable_confirmation_preserves_escape_interrupts_and_editing_keys() {
        assert_eq!(
            confirmation_input("\x1b[A\x1bOB\x1b[?1$y猫\x7fn".as_bytes()),
            Some(false)
        );
        for key in [b'\x1b', b'\x03', b'\x04'] {
            assert_eq!(confirmation_input(&[key]), None, "key {key}");
        }
    }

    #[test]
    fn foreground_request_preempts_background_stdin_owner() {
        let _serial = TEST_LEASE_SERIAL.lock().unwrap();
        let background = acquire_background_stdin().expect("background should acquire stdin");
        let (acquired_tx, acquired_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let foreground = thread::spawn(move || {
            let _owner = acquire_foreground_stdin();
            let _ = acquired_tx.send(());
            let _ = release_rx.recv();
        });

        let deadline = Instant::now() + Duration::from_secs(1);
        while !foreground_stdin_requested() && Instant::now() < deadline {
            thread::yield_now();
        }
        let request_visible = foreground_stdin_requested();
        let background_reacquire_denied = request_visible && acquire_background_stdin().is_none();

        drop(background);
        let foreground_acquired = acquired_rx.recv_timeout(Duration::from_secs(1)).is_ok();
        let _ = release_tx.send(());
        let _ = foreground.join();

        assert!(request_visible, "foreground request was not published");
        assert!(background_reacquire_denied);
        assert!(
            foreground_acquired,
            "foreground did not receive stdin ownership"
        );
        assert!(!foreground_stdin_requested());
    }

    /// Regression test for the turn-end UI wedge: when the background lease
    /// holder never yields (e.g. wedged in a blocking stdin read), the
    /// foreground handshake must time out and proceed degraded instead of
    /// hanging forever before the input box is drawn.
    #[test]
    fn foreground_acquire_degrades_after_timeout_when_lease_wedged() {
        let _serial = TEST_LEASE_SERIAL.lock().unwrap();
        // Wedge the lease directly: hold the mutex without honoring the
        // foreground request, like a listener stuck in `read()`.
        let _wedged = lock_stdin_owner();
        let started = Instant::now();
        let guard = acquire_foreground_stdin_with_timeout(Duration::from_millis(100));
        let elapsed = started.elapsed();
        assert!(
            guard.owner.is_none(),
            "expected a degraded guard without the lease"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "foreground acquire blocked too long: {:?}",
            elapsed
        );
        drop(guard);
        assert!(
            !foreground_stdin_requested(),
            "foreground request was not released"
        );
    }
}
