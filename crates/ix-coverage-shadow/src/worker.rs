//! A worker program: the image that runs is the image that was hashed, and nothing it starts
//! outlives its answer.
//!
//! Linux only. There, the bytes are copied to a sealed memory file, hashed there, and executed from
//! there: no path can be swapped between the hash and the launch, and the kernel refuses any later
//! write. The process that started is then checked to run that very file, before it gets its input.
//! Elsewhere this crate has no such control, so the worker is refused and never launched.
//!
//! Not covered: the libraries the program loads dynamically, and a program that is itself made to
//! execute another one in its place. The hash names the program that was reviewed.

use std::path::Path;
use std::time::Duration;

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
    #[cfg(target_os = "linux")]
    image: std::fs::File,
}

impl Worker {
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

#[cfg(not(target_os = "linux"))]
impl Worker {
    pub fn load(_: &Path, _: &str) -> Result<Self, String> {
        Err("no control over a worker on this platform: not launched".into())
    }

    pub fn run(&self, _: &[&str], _: &[u8], _: Limits) -> Result<Vec<u8>, String> {
        Err("no control over a worker on this platform: not launched".into())
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::collections::BTreeSet;
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command, Stdio};
    use std::sync::{mpsc, Mutex};
    use std::time::Instant;

    /// One worker at a time: whatever appears among our children meanwhile comes from it.
    static ONE: Mutex<()> = Mutex::new(());

    /// How long the processes of a finished or killed worker may take to go.
    const CLEANUP: Duration = Duration::from_secs(5);

    const SEALS: libc::c_int =
        libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;

    fn os(what: &str) -> String {
        format!("{what}: {}", std::io::Error::last_os_error())
    }

    impl Worker {
        /// Read `source` once, seal those bytes, and refuse anything but `expected_sha256`.
        pub fn load(source: &Path, expected_sha256: &str) -> Result<Self, String> {
            let at = |e: std::io::Error| format!("worker {}: {e}", source.display());
            let bytes = std::fs::read(source).map_err(at)?;
            if !bytes.starts_with(b"\x7fELF") {
                return Err(
                    "the worker is not a native program: its interpreter is unknown".into(),
                );
            }
            let mut image = memory_file()?;
            image.write_all(&bytes).map_err(at)?;
            // SAFETY: a call on a descriptor that `image` owns.
            if unsafe { libc::fcntl(image.as_raw_fd(), libc::F_ADD_SEALS, SEALS) } != 0 {
                return Err(os("seal the worker"));
            }
            // SAFETY: the same.
            if unsafe { libc::fcntl(image.as_raw_fd(), libc::F_GET_SEALS) } != SEALS {
                return Err("the copy of the worker is not sealed".into());
            }
            // Hashed after the seal, from the file that will run.
            let mut sealed = Vec::new();
            File::open(path_of(&image))
                .and_then(|mut f| f.read_to_end(&mut sealed))
                .map_err(at)?;
            let sha256 = crate::sha256(&sealed);
            if sha256 != expected_sha256 {
                return Err(format!("the worker is not the expected program: {sha256}"));
            }
            Ok(Self { sha256, image })
        }

        /// Run on `input` within `limits`. Anything but a clean end is an error: too long, too much
        /// output, a failing status, a byte on standard error, or a process left behind.
        ///
        /// Meant for a process that starts nothing else meanwhile: every new child is taken for the
        /// worker's and killed.
        pub fn run(&self, args: &[&str], input: &[u8], limits: Limits) -> Result<Vec<u8>, String> {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            // What the worker leaves behind becomes our child, even from another session or group.
            // SAFETY: changes one attribute of this process.
            if unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) } != 0 {
                return Err(os("adopt the processes of the worker"));
            }
            let ours = children()?;
            let start = Instant::now();
            let mut child = self.spawn(args, limits)?;
            let answer = self.talk(&mut child, input, start, limits);
            let clean = clean_up(&mut child, &ours);
            // Both can fail. A process that could not be stopped matters more.
            match (clean, answer) {
                (Err(e), _) => Err(e),
                (Ok(_), Err(e)) => Err(e),
                (Ok((_, left)), Ok(_)) if left > 0 => {
                    Err(format!("left {left} process(es) behind, now killed"))
                }
                (Ok((status, _)), Ok(_)) if !status.success() => {
                    Err(format!("ended with {status}"))
                }
                (Ok(_), Ok(out)) => Ok(out),
            }
        }

        fn spawn(&self, args: &[&str], limits: Limits) -> Result<Child, String> {
            let me = std::process::id() as libc::pid_t;
            let mut c = Command::new(path_of(&self.image));
            c.args(args)
                .env_clear()
                .current_dir("/")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .process_group(0);
            // SAFETY: only async-signal-safe calls between fork and exec, on values that were
            // copied beforehand.
            unsafe {
                c.pre_exec(move || {
                    let bound = |what, max: u64| {
                        let l = libc::rlimit {
                            rlim_cur: max as libc::rlim_t,
                            rlim_max: max as libc::rlim_t,
                        };
                        libc::setrlimit(what, &l) == 0
                    };
                    // Killed with us, should we be killed. Checked after: we may be gone already.
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) == 0
                        && libc::getppid() == me
                        && bound(libc::RLIMIT_AS, limits.memory)
                        && bound(libc::RLIMIT_CORE, 0)
                        && bound(libc::RLIMIT_FSIZE, 0)
                    {
                        Ok(())
                    } else {
                        Err(std::io::Error::last_os_error())
                    }
                });
            }
            c.spawn().map_err(|e| format!("launch: {e}"))
        }

        fn talk(
            &self,
            child: &mut Child,
            input: &[u8],
            start: Instant,
            limits: Limits,
        ) -> Result<Vec<u8>, String> {
            if !self.is_image_of(child.id()) {
                return Err("the process does not run the hashed image".into());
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
            let left = || limits.time.saturating_sub(start.elapsed());
            let late = |_| "time limit reached".to_string();
            let out = out.recv_timeout(left()).map_err(late)?;
            if out.len() > limits.output {
                return Err("output limit reached".into());
            }
            if !err.recv_timeout(left()).map_err(late)?.is_empty() {
                return Err("wrote to standard error".into());
            }
            while !ended(child.id())? {
                if left().is_zero() {
                    return Err("time limit reached".into());
                }
                std::thread::sleep(Duration::from_micros(200));
            }
            Ok(out)
        }

        /// Whether process `pid` executes our sealed file: same device, same inode.
        pub(super) fn is_image_of(&self, pid: u32) -> bool {
            let id = |m: std::fs::Metadata| (m.dev(), m.ino());
            let running = std::fs::metadata(format!("/proc/{pid}/exe")).map(id);
            matches!((running, self.image.metadata().map(id)), (Ok(a), Ok(b)) if a == b)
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

    fn path_of(image: &File) -> String {
        format!("/proc/self/fd/{}", image.as_raw_fd())
    }

    fn gather(from: impl Read + Send + 'static, max: usize) -> mpsc::Receiver<Vec<u8>> {
        let (send, receive) = mpsc::channel();
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = from.take(max as u64 + 1).read_to_end(&mut bytes);
            let _ = send.send(bytes);
        });
        receive
    }

    /// Whether our child has ended, without collecting it: its id stays its own meanwhile.
    fn ended(pid: u32) -> Result<bool, String> {
        // SAFETY: `info` is plain data that the kernel fills; zero is a valid start.
        unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            let how = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
            if libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, how) != 0 {
                return Err(os("wait for the worker"));
            }
            Ok(info.si_pid() != 0)
        }
    }

    /// Kill the worker if it still runs, then everything it left, however deep or detached.
    /// Returns its status and how many processes it left.
    fn clean_up(
        child: &mut Child,
        ours: &BTreeSet<i32>,
    ) -> Result<(std::process::ExitStatus, usize), String> {
        let until = Instant::now() + CLEANUP;
        let _ = child.kill();
        let status = child.wait().map_err(|e| format!("wait: {e}"))?;
        let mut left = BTreeSet::new();
        // The death of one hands its own children over to us: look again until none is left.
        loop {
            let found: Vec<i32> = children()?.difference(ours).copied().collect();
            if found.is_empty() {
                return Ok((status, left.len()));
            }
            for pid in found {
                left.insert(pid);
                // SAFETY: `pid` is an uncollected child of this process, so the id is still its.
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                    libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG);
                }
            }
            if Instant::now() >= until {
                return Err("a process of the worker could not be stopped".into());
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// The direct children of this process, ended ones included until they are collected.
    fn children() -> Result<BTreeSet<i32>, String> {
        let me = std::process::id().to_string();
        let mut found = BTreeSet::new();
        for entry in std::fs::read_dir("/proc").map_err(|e| format!("/proc: {e}"))? {
            let name = entry.map_err(|e| format!("/proc: {e}"))?.file_name();
            let Some(pid) = name.to_str().and_then(|n| n.parse().ok()) else {
                continue;
            };
            // Gone meanwhile: not ours, since we collect ours ourselves.
            let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
                continue;
            };
            // `pid (name) state parent …`; the name may hold anything, a parenthesis included.
            let parent = stat.rsplit(')').next().and_then(|s| s.split(' ').nth(2));
            if parent == Some(me.as_str()) {
                found.insert(pid);
            }
        }
        Ok(found)
    }
}
