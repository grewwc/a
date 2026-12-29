//! User confirmation shared by native tools and app-server approvals.

use std::{
    future::Future,
    io::{self, IsTerminal},
    sync::{
        Arc, Mutex, TryLockError, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use crate::ai::{background, driver::runtime_ctx, serve_confirm, terminal_session};
use crate::commonw::prompt::prompt_yes_or_no_with_cancellation;

pub(super) const WORKER_CONFIRMATION_TIMEOUT: Duration = Duration::from_secs(120);
const TERMINAL_QUEUE_POLL: Duration = Duration::from_millis(50);
static TERMINAL_CONFIRMATION: Mutex<()> = Mutex::new(());
static PARENT_INTERRUPT: AtomicU64 = AtomicU64::new(0);

pub(super) fn interrupt_worker_confirmations() {
    PARENT_INTERRUPT.fetch_add(1, Ordering::AcqRel);
}

#[derive(Clone)]
pub(in crate::ai) struct ConfirmationChannel {
    transport: ConfirmationTransport,
    worker: bool,
    parent: Option<WorkerParent>,
}

#[derive(Clone)]
enum ConfirmationTransport {
    Serve(serve_confirm::ConfirmationChannel),
    Terminal,
}

impl ConfirmationChannel {
    /// Capture the owning Serve channel or a terminal authorized by the caller.
    pub(in crate::ai) fn current(allow_terminal: bool, worker: bool) -> Option<Self> {
        Self::select(allow_terminal && io::stdout().is_terminal(), worker)
    }

    fn select(allow_terminal: bool, worker: bool) -> Option<Self> {
        let transport = if serve_confirm::active() {
            ConfirmationTransport::Serve(serve_confirm::ConfirmationChannel::current()?)
        } else if allow_terminal
            && !background::is_serve_child()
            && !background::live_background_active()
            && io::stdin().is_terminal()
        {
            ConfirmationTransport::Terminal
        } else {
            return None;
        };
        Some(Self {
            transport,
            worker,
            parent: None,
        })
    }

    pub(super) fn inherited_worker() -> Option<Self> {
        WORKER_CONFIRMATION.try_with(Clone::clone).ok().flatten()
    }

    /// Capture the parent interrupt generation for one pending approval.
    pub(super) fn interruption(&self) -> impl Fn() -> bool + '_ {
        let interrupt = PARENT_INTERRUPT.load(Ordering::Acquire);
        move || {
            self.worker && PARENT_INTERRUPT.load(Ordering::Acquire) != interrupt
                || self.parent.as_ref().is_some_and(WorkerParent::stopping)
        }
    }

    pub(in crate::ai) fn fits_prompt(&self, prompt: &str) -> bool {
        !matches!(self.transport, ConfirmationTransport::Serve(_))
            || serve_confirm::fits_confirmation_frame(prompt)
    }

    pub(in crate::ai) fn ask(
        &self,
        prompt: &str,
        terminal_prompt: &str,
        cancelled: impl Fn() -> bool,
    ) -> Option<bool> {
        let answer = match &self.transport {
            ConfirmationTransport::Serve(channel) => channel.ask(prompt, self.worker, &cancelled),
            ConfirmationTransport::Terminal => {
                ask_terminal(terminal_prompt, self.worker, &cancelled)
            }
        };
        answer.filter(|_| !cancelled())
    }
}

fn ask_terminal(prompt: &str, worker: bool, cancelled: impl Fn() -> bool) -> Option<bool> {
    let deadline = worker.then(|| Instant::now() + WORKER_CONFIRMATION_TIMEOUT);
    let attachment = terminal_session::confirmation_client()?;
    let interrupted = || {
        cancelled()
            || deadline.is_some_and(|deadline| Instant::now() >= deadline)
            || terminal_session::confirmation_client() != Some(attachment)
    };
    // Queue behind other confirmations before starting the stdin lease handshake.
    let _confirmation = loop {
        if interrupted() {
            return None;
        }
        match TERMINAL_CONFIRMATION.try_lock() {
            Ok(guard) => break guard,
            Err(TryLockError::Poisoned(error)) => break error.into_inner(),
            Err(TryLockError::WouldBlock) => std::thread::sleep(TERMINAL_QUEUE_POLL),
        }
    };
    let _attachment = terminal_session::hold_confirmation_client(attachment)?;
    prompt_yes_or_no_with_cancellation(prompt, interrupted).filter(|_| !interrupted())
}

#[derive(Clone)]
struct WorkerParent {
    parent_open: Weak<()>,
    parent_cancel: Arc<AtomicBool>,
}

impl WorkerParent {
    fn stopping(&self) -> bool {
        self.parent_open.strong_count() == 0 || self.parent_cancel.load(Ordering::Acquire)
    }
}

tokio::task_local! {
    static WORKER_CONFIRMATION: Option<ConfirmationChannel>;
}

/// Keep worker confirmations open across foreground turns and scheduler waits.
pub(super) async fn with_worker_confirmations<F: Future>(
    allow_terminal: bool,
    parent_cancel: Arc<AtomicBool>,
    run: F,
) -> F::Output {
    let open = Arc::new(());
    let channel = ConfirmationChannel::current(allow_terminal, true).map(|mut channel| {
        channel.parent = Some(WorkerParent {
            parent_open: Arc::downgrade(&open),
            parent_cancel,
        });
        channel
    });
    WORKER_CONFIRMATION.scope(channel, run).await
}

pub(super) fn inherit_worker_confirmation<F: Future>(run: F) -> impl Future<Output = F::Output> {
    let confirmation = ConfirmationChannel::inherited_worker();
    WORKER_CONFIRMATION.scope(confirmation, run)
}

/// Cancellation for one native command or permission batch.
pub(super) struct NativeConfirmation<'a> {
    cancel: &'a AtomicBool,
    shutdown: &'a AtomicBool,
    worker: bool,
    parent: Option<ConfirmationChannel>,
    parent_interrupt: u64,
}

impl<'a> NativeConfirmation<'a> {
    pub(super) fn new(cancel: &'a AtomicBool, shutdown: &'a AtomicBool) -> Self {
        let worker =
            runtime_ctx::current_subagent_depth() > 0 || !runtime_ctx::terminal_output_enabled();
        Self {
            cancel,
            shutdown,
            worker,
            parent: worker.then(ConfirmationChannel::inherited_worker).flatten(),
            parent_interrupt: PARENT_INTERRUPT.load(Ordering::Acquire),
        }
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
            || self.shutdown.load(Ordering::Acquire)
            || (self.worker && PARENT_INTERRUPT.load(Ordering::Acquire) != self.parent_interrupt)
            || self
                .parent
                .as_ref()
                .and_then(|channel| channel.parent.as_ref())
                .is_some_and(WorkerParent::stopping)
    }

    /// Keep native prompt wording and use the parent's transport for workers.
    pub(super) fn ask(&self, prompt: &str, danger: bool) -> Result<Option<bool>, &'static str> {
        if self.is_cancelled() {
            return Ok(None);
        }
        let channel = self
            .parent
            .as_ref()
            .cloned()
            .or_else(|| ConfirmationChannel::select(!self.worker, self.worker))
            .ok_or("no interactive terminal or Serve confirmation channel is available")?;
        let worker_prompt;
        let prompt = if self.worker {
            let source = runtime_ctx::SUBAGENT_TASK_ID.try_with(|id| format!("Subagent {id}"));
            worker_prompt = format!("\n[{}] {prompt}", source.as_deref().unwrap_or("Subagent"));
            if !channel.fits_prompt(&worker_prompt) {
                return Err("the prompt exceeds the Serve confirmation frame limit");
            }
            &worker_prompt
        } else {
            prompt
        };
        let danger_prompt;
        let terminal_prompt = if danger {
            danger_prompt = format!("\x1b[31m{prompt}\x1b[0m");
            &danger_prompt
        } else {
            prompt
        };
        let ask = || channel.ask(prompt, terminal_prompt, || self.is_cancelled());
        // Permission middleware is driven synchronously. Let the scheduler run
        // task cancellation and timeout paths while a confirmation is pending.
        let answer = if tokio::runtime::Handle::try_current().is_ok_and(|handle| {
            handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
        }) {
            tokio::task::block_in_place(ask)
        } else {
            ask()
        };
        Ok(answer)
    }
}
