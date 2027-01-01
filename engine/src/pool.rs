use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::thread::{self, JoinHandle};

type JobFn = unsafe fn(*const (), usize, usize);

struct Shared {
    n_threads: usize,
    epoch: AtomicUsize,
    done: AtomicUsize,
    parked: AtomicUsize,
    stop: AtomicBool,
    job_fn: AtomicUsize,
    job_ctx: AtomicUsize,
    park_lock: Mutex<usize>,
    park_cv: Condvar,
}

/// Low-latency persistent thread pool for synchronous data-parallel inference ops.
/// Workers spin briefly between consecutive matrix multiplications in a token step,
/// then park on a Condvar so idle CPU usage drops to zero between prompts.
pub struct ThreadPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let shared = Arc::new(Shared {
            n_threads,
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            job_fn: AtomicUsize::new(0),
            job_ctx: AtomicUsize::new(0),
            park_lock: Mutex::new(0),
            park_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let s = Arc::clone(&shared);
            handles.push(thread::spawn(move || worker_loop(s, tid)));
        }
        Self { shared, handles }
    }

    pub fn default_threads() -> usize {
        for key in ["PRAWN_THREADS", "RAYON_NUM_THREADS"] {
            if let Ok(val) = std::env::var(key)
                && let Ok(n) = val.parse::<usize>()
                && n >= 1
            {
                return n.min(64);
            }
        }
        let logical = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let budget = std::env::var("PRAWN_BUDGET").unwrap_or_else(|_| "balanced".into());
        match budget.to_ascii_lowercase().as_str() {
            "quiet" => {
                if logical <= 4 {
                    (logical / 2).max(1)
                } else {
                    (logical / 4).clamp(2, 4)
                }
            }
            "max" => {
                if logical >= 8 {
                    (logical / 2).min(16)
                } else {
                    logical.max(1)
                }
            }
            _ => {
                // Balanced default: reserve >=50% of logical capacity so foreground apps stay smooth.
                // Cap 12..=22-thread Intel hybrid laptops (e.g. Core Ultra 125H=18T, 155H=22T) at 6
                // threads so barrier-synced GEMV avoids spilling onto slow SoC-tile LP-E cores.
                if logical <= 2 {
                    1
                } else if logical <= 4 {
                    (logical - 1).max(2)
                } else if logical <= 8 {
                    (logical / 2).max(2)
                } else if logical <= 22 {
                    (logical / 2).min(6)
                } else {
                    (logical / 2).min(8)
                }
            }
        }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// Execute `f(tid, n_threads)` synchronously across all threads (tid 0 on caller).
    pub fn run<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let n = self.shared.n_threads;
        if n <= 1 {
            f(0, 1);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            n: usize,
        ) {
            let f = unsafe { &*(ctx as *const F) };
            f(tid, n);
        }
        let fn_ptr: JobFn = trampoline::<F>;
        let ctx_ptr: *const () = (&f as *const F).cast();
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.job_fn.store(fn_ptr as usize, Ordering::Relaxed);
        self.shared
            .job_ctx
            .store(ctx_ptr as usize, Ordering::Relaxed);
        let next_epoch = self.shared.epoch.load(Ordering::Relaxed) + 1;
        // SeqCst fence with worker's SeqCst parked.fetch_add + epoch.load prevents lost wakeups.
        self.shared.epoch.store(next_epoch, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let mut guard = self.shared.park_lock.lock().unwrap();
            *guard = next_epoch;
            self.shared.park_cv.notify_all();
        }
        // Main thread runs shard 0.
        f(0, n);
        // Wait for worker threads 1..n.
        let expected = n - 1;
        while self.shared.done.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }
}

fn worker_loop(shared: Arc<Shared>, tid: usize) {
    let mut seen_epoch = 0usize;
    let n = shared.n_threads;
    loop {
        let mut spins = 0u32;
        let mut cur = shared.epoch.load(Ordering::Acquire);
        while cur == seen_epoch {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            if spins < 40_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                shared.parked.fetch_add(1, Ordering::SeqCst);
                let mut guard = shared.park_lock.lock().unwrap();
                cur = shared.epoch.load(Ordering::SeqCst);
                while cur == seen_epoch && !shared.stop.load(Ordering::SeqCst) {
                    guard = shared.park_cv.wait(guard).unwrap();
                    cur = shared.epoch.load(Ordering::SeqCst);
                }
                drop(guard);
                shared.parked.fetch_sub(1, Ordering::SeqCst);
                if shared.stop.load(Ordering::Acquire) {
                    return;
                }
                break;
            }
            cur = shared.epoch.load(Ordering::Acquire);
        }
        seen_epoch = cur;
        let fn_addr = shared.job_fn.load(Ordering::Relaxed);
        let ctx_addr = shared.job_ctx.load(Ordering::Relaxed);
        if fn_addr != 0 {
            let job: JobFn = unsafe { std::mem::transmute(fn_addr) };
            unsafe { job(ctx_addr as *const (), tid, n) };
        }
        shared.done.fetch_add(1, Ordering::Release);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let mut guard = self.shared.park_lock.lock().unwrap();
            *guard = guard.wrapping_add(1);
            self.shared.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
