//! An approved worker program: the image launched is the image that was hashed, and what it can do is
//! listed.
//!
//! Linux on x86-64 only. There:
//!
//! - *Image.* The bytes are copied to a sealed memory file, hashed there, and executed from that
//!   descriptor. No path can be swapped in between, and the kernel refuses any later write.
//! - *Confinement.* A kernel filter lists the system calls the worker may make; any other kills it.
//!   Creating a process or a thread, opening a file for writing, creating, truncating, renaming or
//!   deleting one, and opening a socket are not in the list. Having no descendant, the worker is
//!   stopped for good when it is killed, by us or because we died.
//! - *Proof before use.* The input is sent only once the running process is seen to execute the hashed
//!   file under our filter. If any step cannot be set up, nothing is launched, or what was is killed.
//! - *Stop.* `stop` and the deadline are looked at before the launch, before the input is sent, and
//!   once more after each thing that comes back. An answer that is there too late is not used.
//!
//! Elsewhere this crate has no such control, so the worker is refused and never launched.
//!
//! **This is a guard around a program that was reviewed, not a cell for a hostile one.** It may read
//! any file that we may, the libraries it loads are not hashed, and the filter recognizes our own
//! launch by its arguments, which is not a right that the kernel takes back after one use (see
//! `filter`). Run it where there is no secret to read.

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Larger programs are not read.
pub const MAX_PROGRAM: u64 = 64 << 20;

/// Bounds of one launch.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// From the launch to the end of the program.
    pub time: Duration,
    /// Bytes on standard output.
    pub output: usize,
    /// Address space, in bytes.
    pub memory: u64,
}

pub struct Worker {
    sha256: String,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    image: std::fs::File,
}

impl Worker {
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

/// At most one byte more than `max`: enough to know that there was more.
fn read_up_to(from: impl Read, max: u64) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    from.take(max + 1).read_to_end(&mut bytes).map(|_| bytes)
}

/// Read a regular file of `max` bytes at most. Nothing beyond is read.
pub fn read_file(path: &Path, max: u64) -> Result<Vec<u8>, String> {
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut options = std::fs::File::options();
    options.read(true);
    // Opening a pipe would wait for its other end.
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK);
    let file = options.open(path).map_err(at)?;
    // Asked of what was opened, not of its name: the name may lead elsewhere by now.
    let known = file.metadata().map_err(at)?;
    if !known.is_file() {
        return Err(format!("{}: not a file", path.display()));
    }
    let mut bytes = Vec::new();
    if known.len() <= max {
        // It may have grown since.
        bytes = read_up_to(file, max).map_err(at)?;
    }
    if known.len().max(bytes.len() as u64) > max {
        return Err(format!("{}: larger than {max} bytes", path.display()));
    }
    Ok(bytes)
}

/// Workers launched and not yet seen to end.
static LEFT: AtomicUsize = AtomicUsize::new(0);

/// Whether every worker that this process launched was seen to end.
pub fn none_left() -> bool {
    LEFT.load(Ordering::SeqCst) == 0
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
impl Worker {
    pub fn load(_: &Path, _: &str) -> Result<Self, String> {
        Err("no control over a worker on this platform: not launched".into())
    }

    pub fn run(
        &self,
        _: &[&str],
        _: &[u8],
        _: Limits,
        _: &dyn Fn() -> bool,
    ) -> Result<Vec<u8>, String> {
        Err("no control over a worker on this platform: not launched".into())
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use super::*;
    use crate::filter;
    use std::ffi::CString;
    use std::fs::File;
    use std::io::{Error, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::sync::{mpsc, Mutex, MutexGuard, TryLockError};
    use std::time::Instant;

    /// One worker at a time, so that the bounds of one are the bounds of all.
    static ONE: Mutex<()> = Mutex::new(());

    /// How long a killed worker may take to go.
    const CLEANUP: Duration = Duration::from_secs(5);
    /// How often a wait looks at the clock and at `stop`.
    const STEP: Duration = Duration::from_millis(20);

    const SEALS: libc::c_int =
        libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;

    fn os(what: &str) -> String {
        format!("{what}: {}", Error::last_os_error())
    }

    impl Worker {
        /// Read `source` once, seal those bytes, and refuse anything but `expected_sha256`.
        pub fn load(source: &Path, expected_sha256: &str) -> Result<Self, String> {
            let bytes = read_file(source, MAX_PROGRAM).map_err(|e| format!("worker {e}"))?;
            if !bytes.starts_with(b"\x7fELF") {
                return Err(
                    "the worker is not a native program: its interpreter is unknown".into(),
                );
            }
            let at = |e: Error| format!("copy of the worker: {e}");
            let mut image = memory_file()?;
            image.write_all(&bytes).map_err(at)?;
            // SAFETY: calls on a descriptor that `image` owns.
            let sealed = unsafe {
                libc::fcntl(image.as_raw_fd(), libc::F_ADD_SEALS, SEALS) == 0
                    && libc::fcntl(image.as_raw_fd(), libc::F_GET_SEALS) == SEALS
            };
            if !sealed {
                return Err("the copy of the worker is not sealed".into());
            }
            // Hashed after the seal, from the file that will run.
            let kept = File::open(format!("/proc/self/fd/{}", image.as_raw_fd()))
                .and_then(|f| read_up_to(f, MAX_PROGRAM))
                .map_err(at)?;
            let sha256 = crate::sha256(&kept);
            if sha256 != expected_sha256 {
                return Err(format!("the worker is not the expected program: {sha256}"));
            }
            Ok(Self { sha256, image })
        }

        /// Run on `input` within `limits`, or until `stop` says so. Anything but a clean end is an
        /// error: too long, too much output, a failing status, a byte on standard error, a pipe that
        /// cannot be read, or a system call that is not allowed.
        ///
        /// Once `stop` has said yes, it is not asked again and nothing more is started.
        pub fn run(
            &self,
            args: &[&str],
            input: &[u8],
            limits: Limits,
            stop: &dyn Fn() -> bool,
        ) -> Result<Vec<u8>, String> {
            let _one = turn(stop)?;
            let until = Instant::now() + limits.time;
            let wait = Wait { until, stop };
            wait.still()?;
            LEFT.fetch_add(1, Ordering::SeqCst);
            let answer = match self.spawn(args, limits) {
                // Nothing runs: the launch waits for the end of a process that could not become it.
                Err(why) => Err(why),
                Ok(mut child) => {
                    let answer = self.talk(&mut child, input, limits, &wait);
                    if answer.is_err() && !end(&mut child) {
                        // It stays counted.
                        return Err("the worker could not be stopped".into());
                    }
                    answer
                }
            };
            LEFT.fetch_sub(1, Ordering::SeqCst);
            answer
        }

        fn spawn(&self, args: &[&str], limits: Limits) -> Result<Child, String> {
            let text = |s: &str| CString::new(s).map_err(|e| format!("argument: {e}"));
            let words = [&["worker"], args].concat();
            let words: Vec<CString> = words.into_iter().map(text).collect::<Result<_, _>>()?;
            let mut argv: Vec<*const libc::c_char> = words.iter().map(|w| w.as_ptr()).collect();
            argv.push(std::ptr::null());
            let envp: Vec<*const libc::c_char> = vec![std::ptr::null()];
            let no_path = text("")?;
            // Plain numbers from here on. What they point to lives until this function returns, and
            // the new process has its own copy of it at the same places.
            let launch = [
                self.image.as_raw_fd() as u64,
                no_path.as_ptr() as u64,
                argv.as_ptr() as u64,
                envp.as_ptr() as u64,
                libc::AT_EMPTY_PATH as u64,
            ];
            let filter = filter::program(launch);
            let me = std::process::id() as libc::pid_t;
            // The name is for messages only: the launch happens in `pre_exec`, from the descriptor.
            let mut c = Command::new("/nonexistent/worker");
            c.current_dir("/")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            // SAFETY: between fork and exec, only system calls, on values made beforehand.
            unsafe {
                c.pre_exec(move || {
                    let memory = libc::rlimit {
                        rlim_cur: limits.memory,
                        rlim_max: limits.memory,
                    };
                    let no_core = libc::rlimit {
                        rlim_cur: 0,
                        rlim_max: 0,
                    };
                    let ready = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) == 0
                        // We may have died just before the line above.
                        && libc::getppid() == me
                        && libc::setrlimit(libc::RLIMIT_CORE, &no_core) == 0
                        && libc::setrlimit(libc::RLIMIT_AS, &memory) == 0
                        // Whatever we inherited ourselves stays here.
                        && libc::syscall(
                            libc::SYS_close_range,
                            3,
                            libc::c_uint::MAX,
                            libc::CLOSE_RANGE_CLOEXEC,
                        ) == 0
                        && filter::install(&filter);
                    if ready {
                        let [fd, path, argv, envp, flags] = launch;
                        libc::syscall(libc::SYS_execveat, fd, path, argv, envp, flags);
                    }
                    Err(Error::last_os_error())
                });
            }
            let child = c.spawn().map_err(|e| format!("not launched: {e}"));
            drop((no_path, argv, envp, words));
            child
        }

        fn talk(
            &self,
            child: &mut Child,
            input: &[u8],
            limits: Limits,
            wait: &Wait,
        ) -> Result<Vec<u8>, String> {
            if !self.is_image_of(child.id()) {
                return Err("the process does not run the hashed image".into());
            }
            if !is_confined(child.id()) {
                return Err("the process is not confined".into());
            }
            let (Some(mut stdin), Some(stdout), Some(stderr)) =
                (child.stdin.take(), child.stdout.take(), child.stderr.take())
            else {
                return Err("no pipes".into());
            };
            let input = input.to_vec();
            wait.still()?;
            // A worker that does not read its input is judged on its answer, like any other.
            std::thread::spawn(move || stdin.write_all(&input));
            let (out, err) = (gather(stdout, limits.output), gather(stderr, 0));
            let out = wait.for_some(|step| received(&out, step))??;
            if out.len() > limits.output {
                return Err("output limit reached".into());
            }
            let err = wait.for_some(|step| received(&err, step))??;
            let status: ExitStatus = wait.for_some(|_| {
                let status = child.try_wait().ok().flatten();
                if status.is_none() {
                    std::thread::sleep(Duration::from_micros(200));
                }
                status
            })?;
            // `still` has just been asked, after the end of the worker: from here on, only checks.
            // The status first: a worker killed by the filter may have said why before.
            if !status.success() {
                return Err(format!("ended with {status}"));
            }
            if !err.is_empty() {
                return Err("wrote to standard error".into());
            }
            Ok(out)
        }

        /// Whether process `pid` executes our sealed file: same device, same inode.
        fn is_image_of(&self, pid: u32) -> bool {
            let id = |m: std::fs::Metadata| (m.dev(), m.ino());
            let running = std::fs::metadata(format!("/proc/{pid}/exe")).map(id);
            matches!((running, self.image.metadata().map(id)), (Ok(a), Ok(b)) if a == b)
        }
    }

    /// Whether the kernel says that `pid` can gain no privilege and has one filter more than this
    /// thread, which made it. A container often runs all of us under a filter of its own: having one
    /// proves nothing.
    fn is_confined(pid: u32) -> bool {
        let says = |who: &str, what: &str| -> Option<u32> {
            let status = std::fs::read_to_string(format!("/proc/{who}/status")).ok()?;
            let value = status.lines().find_map(|l| l.strip_prefix(what))?;
            value.trim().parse().ok()
        };
        let pid = pid.to_string();
        let ours = says("thread-self", "Seccomp_filters:");
        says(&pid, "NoNewPrivs:") == Some(1)
            && says(&pid, "Seccomp:") == Some(2)
            && ours.is_some_and(|n| says(&pid, "Seccomp_filters:") == Some(n + 1))
    }

    /// Wait for the turn of this launch, unless `stop` says so first.
    fn turn(stop: &dyn Fn() -> bool) -> Result<MutexGuard<'static, ()>, String> {
        loop {
            match ONE.try_lock() {
                Ok(one) => return Ok(one),
                Err(TryLockError::Poisoned(one)) => return Ok(one.into_inner()),
                Err(TryLockError::WouldBlock) if stop() => return Err(ABANDONED.into()),
                Err(TryLockError::WouldBlock) => std::thread::sleep(STEP),
            }
        }
    }

    /// Kill the worker and see it end. It has no descendant: this ends all of it.
    fn end(child: &mut Child) -> bool {
        let _ = child.kill();
        let given_up = Instant::now() + CLEANUP;
        while !matches!(child.try_wait(), Ok(Some(_))) {
            if Instant::now() >= given_up {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    const ABANDONED: &str = "the run was abandoned";

    struct Wait<'a> {
        until: Instant,
        stop: &'a dyn Fn() -> bool,
    }

    impl Wait<'_> {
        /// Whether to go on. `stop` first: it may take time itself.
        fn still(&self) -> Result<(), String> {
            if (self.stop)() {
                return Err(ABANDONED.into());
            }
            if Instant::now() >= self.until {
                return Err("time limit reached".into());
            }
            Ok(())
        }

        /// Ask `f` for its value, a short step at a time. What it gives counts only if there is still
        /// reason to go on once it is there.
        fn for_some<T>(&self, mut f: impl FnMut(Duration) -> Option<T>) -> Result<T, String> {
            loop {
                let left = self.until.saturating_duration_since(Instant::now());
                let some = f(left.min(STEP));
                self.still()?;
                if let Some(t) = some {
                    return Ok(t);
                }
            }
        }
    }

    fn memory_file() -> Result<File, String> {
        // Asks for an executable file where the kernel wants that said (6.3 and later).
        const MFD_EXEC: libc::c_uint = 0x10;
        let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
        for flags in [flags | MFD_EXEC, flags] {
            // SAFETY: the name is a terminated string; a new descriptor comes back, or -1.
            let fd = unsafe { libc::memfd_create(c"ix-shadow-worker".as_ptr(), flags) };
            if fd >= 0 {
                // SAFETY: `fd` is new and nobody else owns it.
                return Ok(unsafe { File::from_raw_fd(fd) });
            }
        }
        Err(os("memory file for the worker"))
    }

    /// All that a pipe gives, one byte more than `max` at most, or why it could not be read.
    type Gathered = Result<Vec<u8>, String>;

    fn gather(from: impl Read + Send + 'static, max: usize) -> mpsc::Receiver<Gathered> {
        let (send, receive) = mpsc::channel();
        std::thread::spawn(move || {
            let read = read_up_to(from, max as u64);
            let _ = send.send(read.map_err(|e| format!("output of the worker: {e}")));
        });
        receive
    }

    fn received(from: &mpsc::Receiver<Gathered>, step: Duration) -> Option<Gathered> {
        match from.recv_timeout(step) {
            Ok(all) => Some(all),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Some(Err("output of the worker: not read".into()))
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn one_byte_too_many_is_enough() {
            let read = |max| read_up_to(std::io::repeat(7).take(100), max).unwrap().len();
            assert_eq!((read(5), read(99), read(1000)), (6, 100, 100));
        }

        /// A pipe that fails is not an empty one.
        #[test]
        fn a_failed_read_is_not_an_empty_output() {
            struct Fails(usize);
            impl Read for Fails {
                fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
                    if self.0 == 0 {
                        return Err(Error::other("no more"));
                    }
                    let n = self.0.min(into.len());
                    self.0 -= n;
                    Ok(n)
                }
            }
            let wait = Duration::from_secs(10);
            for before in [0, 3] {
                let got = received(&gather(Fails(before), 10), wait).unwrap();
                assert!(got.unwrap_err().contains("no more"));
            }
            assert_eq!(received(&gather(&b""[..], 0), wait), Some(Ok(vec![])));
            let (send, nobody) = mpsc::channel();
            drop(send);
            assert!(received(&nobody, wait).unwrap().is_err());
        }

        /// Neither a program without a filter, nor one that only has what we run under ourselves.
        #[test]
        fn a_filter_that_is_not_ours_proves_nothing() {
            let confined = || {
                let mut other = Command::new("sleep").arg("60").spawn().unwrap();
                let confined = is_confined(other.id());
                other.kill().unwrap();
                other.wait().unwrap();
                confined
            };
            assert!(!confined());
            let filtered = std::thread::spawn(move || {
                let all = libc::sock_filter {
                    code: (libc::BPF_RET | libc::BPF_K) as u16,
                    jt: 0,
                    jf: 0,
                    k: libc::SECCOMP_RET_ALLOW,
                };
                // SAFETY: it allows everything, on this thread only, which ends here.
                assert!(unsafe { filter::install(&[all]) });
                confined()
            });
            assert!(!filtered.join().unwrap());
            assert!(!is_confined(u32::MAX));
        }
    }
}
