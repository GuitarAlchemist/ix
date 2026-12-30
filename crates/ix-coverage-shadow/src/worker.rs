//! A worker program: the image that runs is the image that was hashed, and it can do nothing but
//! read, compute and answer.
//!
//! Linux on x86-64 only. There:
//!
//! - *Image.* The bytes are copied to a sealed memory file, hashed there, and executed from that
//!   descriptor. No path can be swapped in between, and the kernel refuses any later write.
//! - *Confinement.* A kernel filter lists the system calls the worker may make; any other kills it.
//!   It cannot create a process or a thread, execute anything else, open a file for writing, create,
//!   truncate, rename or delete one, or open a socket. Having no descendant, it is stopped for good
//!   when it is killed, by us or because we died.
//! - *Proof before use.* The input is sent only once the running process is seen to execute the hashed
//!   file under our filter. If any step cannot be set up, nothing is launched, or what was is killed.
//!
//! Elsewhere this crate has no such control, so the worker is refused and never launched.
//!
//! Not covered: the libraries the program loads, and what it reads. It may read any file that we may.

use std::io::Read;
use std::path::Path;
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
    let known = std::fs::metadata(path).map_err(at)?;
    // Before opening: a pipe would block there.
    if !known.is_file() {
        return Err(format!("{}: not a file", path.display()));
    }
    let mut bytes = Vec::new();
    if known.len() <= max {
        let file = std::fs::File::open(path).map_err(at)?;
        // It may have grown since.
        bytes = read_up_to(file, max).map_err(at)?;
    }
    if known.len().max(bytes.len() as u64) > max {
        return Err(format!("{}: larger than {max} bytes", path.display()));
    }
    Ok(bytes)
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
    use std::sync::{mpsc, Mutex};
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
        /// error: too long, too much output, a failing status, a byte on standard error, or a
        /// system call that is not allowed.
        pub fn run(
            &self,
            args: &[&str],
            input: &[u8],
            limits: Limits,
            stop: &dyn Fn() -> bool,
        ) -> Result<Vec<u8>, String> {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let until = Instant::now() + limits.time;
            let mut child = self.spawn(args, limits)?;
            let answer = self.talk(&mut child, input, limits, &Wait { until, stop });
            if answer.is_err() {
                // It has no descendant: this ends all of it.
                let _ = child.kill();
                let given_up = Instant::now() + CLEANUP;
                while !matches!(child.try_wait(), Ok(Some(_))) {
                    if Instant::now() >= given_up {
                        return Err("the worker could not be stopped".into());
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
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
            // A worker that does not read its input is judged on its answer, like any other.
            std::thread::spawn(move || stdin.write_all(&input));
            let (out, err) = (gather(stdout, limits.output), gather(stderr, 0));
            let out = wait.for_some(|step| out.recv_timeout(step).ok())?;
            if out.len() > limits.output {
                return Err("output limit reached".into());
            }
            let err = wait.for_some(|step| err.recv_timeout(step).ok())?;
            let status: ExitStatus = wait.for_some(|_| {
                let status = child.try_wait().ok().flatten();
                if status.is_none() {
                    std::thread::sleep(Duration::from_micros(200));
                }
                status
            })?;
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

    struct Wait<'a> {
        until: Instant,
        stop: &'a dyn Fn() -> bool,
    }

    impl Wait<'_> {
        /// Ask `f` for its value, a short step at a time, until the time is up or `stop` says so.
        fn for_some<T>(&self, mut f: impl FnMut(Duration) -> Option<T>) -> Result<T, String> {
            loop {
                let left = self.until.saturating_duration_since(Instant::now());
                if let Some(t) = f(left.min(STEP)) {
                    return Ok(t);
                }
                if left.is_zero() {
                    return Err("time limit reached".into());
                }
                if (self.stop)() {
                    return Err("the run was abandoned".into());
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

    fn gather(from: impl Read + Send + 'static, max: usize) -> mpsc::Receiver<Vec<u8>> {
        let (send, receive) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = send.send(read_up_to(from, max as u64).unwrap_or_default());
        });
        receive
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn one_byte_too_many_is_enough() {
            let read = |max| read_up_to(std::io::repeat(7).take(100), max).unwrap().len();
            assert_eq!((read(5), read(99), read(1000)), (6, 100, 100));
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
