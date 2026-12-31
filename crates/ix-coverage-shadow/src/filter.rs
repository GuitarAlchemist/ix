//! The system calls of a confined worker: a list of what it may do. Anything else kills it.
//!
//! What is allowed is what a dynamically linked, single-threaded program needs to load itself, use
//! memory, read files and its input, sleep, and write to its two outputs.
//!
//! The list narrows what an approved program can do by mistake. It is not a general isolation of
//! hostile code: see [`program`] for the launch, and the kernel itself is trusted.

use libc::{sock_filter, BPF_ABS, BPF_JEQ, BPF_JMP, BPF_JSET, BPF_K, BPF_LD, BPF_RET, BPF_W};

/// `AUDIT_ARCH_X86_64`. Another value means another numbering of the calls.
const ARCH: u32 = 0xc000_003e;

/// Allowed whatever the arguments. None of them changes anything outside the process.
const FREE: [libc::c_long; 41] = [
    libc::SYS_read,
    libc::SYS_readv,
    libc::SYS_pread64,
    libc::SYS_lseek,
    libc::SYS_close,
    libc::SYS_stat,
    libc::SYS_fstat,
    libc::SYS_lstat,
    libc::SYS_newfstatat,
    libc::SYS_statx,
    libc::SYS_access,
    libc::SYS_faccessat,
    libc::SYS_faccessat2,
    libc::SYS_readlink,
    libc::SYS_readlinkat,
    libc::SYS_getcwd,
    libc::SYS_mmap,
    libc::SYS_mprotect,
    libc::SYS_munmap,
    libc::SYS_mremap,
    libc::SYS_madvise,
    libc::SYS_brk,
    libc::SYS_rt_sigaction,
    libc::SYS_rt_sigprocmask,
    libc::SYS_rt_sigreturn,
    libc::SYS_sigaltstack,
    libc::SYS_arch_prctl,
    libc::SYS_set_tid_address,
    libc::SYS_set_robust_list,
    libc::SYS_rseq,
    libc::SYS_futex,
    libc::SYS_poll,
    libc::SYS_getrandom,
    libc::SYS_getpid,
    libc::SYS_gettid,
    libc::SYS_sched_getaffinity,
    libc::SYS_clock_gettime,
    libc::SYS_nanosleep,
    libc::SYS_clock_nanosleep,
    libc::SYS_exit,
    libc::SYS_exit_group,
];

/// Any of these in the flags of `openat` could write, create or truncate.
const WRITING: u32 =
    (libc::O_ACCMODE | libc::O_CREAT | libc::O_TRUNC | libc::O_TMPFILE & !libc::O_DIRECTORY) as u32;

/// The filter, for a process that has one launch left to make: `execveat` with exactly the five
/// arguments `launch`.
///
/// This recognizes our launch by its arguments. It is **not** a right that is used up: the kernel
/// would let the same five values through again. Three of them are addresses in memory that the
/// launch discards, which the new program is not told. A program written to do so could look for them
/// (it may read files, `/proc` among them), put something there and launch again. What it would get
/// is another image under this same filter and these same limits, and no more than it can already do
/// by mapping other code. So the hashed image is what we launched and saw running before the input,
/// not a promise about what a hostile program does later.
pub fn program(launch: [u64; 5]) -> Vec<sock_filter> {
    let mut p = vec![
        load(4),
        jump(BPF_JEQ, ARCH, 1, 0),
        stop(libc::SECCOMP_RET_KILL_PROCESS),
        load(0),
    ];
    for call in FREE {
        rule(&mut p, call, vec![]);
    }
    // One of two outputs, and no other descriptor.
    for call in [libc::SYS_write, libc::SYS_writev] {
        let to_output = vec![load(low(0)), jump(BPF_JEQ, 1, 1, 0), jump(BPF_JEQ, 2, 0, 1)];
        rule(&mut p, call, to_output);
    }
    // Ask for a limit, never set one. Ask whether a descriptor is a terminal, or open.
    rule(&mut p, libc::SYS_prlimit64, equal(2, 0, 0));
    for (call, question) in [
        (libc::SYS_ioctl, libc::TCGETS as u32),
        (libc::SYS_fcntl, libc::F_GETFD as u32),
    ] {
        // The kernel itself reads only this half of it.
        rule(
            &mut p,
            call,
            vec![load(low(1)), jump(BPF_JEQ, question, 0, 1)],
        );
    }
    let reading = vec![load(low(2)), jump(BPF_JSET, WRITING, 1, 0)];
    rule(&mut p, libc::SYS_openat, reading);
    let mut this_one = Vec::new();
    for (i, value) in (0u32..).zip(launch) {
        let after = 4 * (launch.len() as u8 - 1 - i as u8);
        this_one.extend(equal(i, value, after));
    }
    rule(&mut p, libc::SYS_execveat, this_one);
    p.push(stop(libc::SECCOMP_RET_KILL_PROCESS));
    p
}

/// Install `filter` on this thread, for good. False when the kernel refuses.
///
/// # Safety
/// Nothing beyond two system calls: it may be used between fork and exec.
pub unsafe fn install(filter: &[sock_filter]) -> bool {
    let program = libc::sock_fprog {
        len: filter.len() as libc::c_ushort,
        filter: filter.as_ptr() as *mut sock_filter,
    };
    libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0
        && libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_FILTER, &program) == 0
}

/// `call` is allowed if `test` falls through to its end, and kills if it jumps one further.
fn rule(p: &mut Vec<sock_filter>, call: libc::c_long, test: Vec<sock_filter>) {
    let skip = test.len() as u8 + 2;
    p.push(jump(BPF_JEQ, call as u32, 0, skip));
    p.extend(test);
    p.push(stop(libc::SECCOMP_RET_ALLOW));
    p.push(stop(libc::SECCOMP_RET_KILL_PROCESS));
}

/// Argument `i` is `value`, in both halves. `after` instructions of the test follow.
fn equal(i: u32, value: u64, after: u8) -> Vec<sock_filter> {
    vec![
        load(low(i)),
        jump(BPF_JEQ, value as u32, 0, after + 3),
        load(low(i) + 4),
        jump(BPF_JEQ, (value >> 32) as u32, 0, after + 1),
    ]
}

/// Place of the low half of argument `i` in what the kernel shows of a call.
fn low(i: u32) -> u32 {
    16 + 8 * i
}

fn load(at: u32) -> sock_filter {
    code(BPF_LD | BPF_W | BPF_ABS, at, 0, 0)
}

fn jump(kind: u32, k: u32, yes: u8, no: u8) -> sock_filter {
    code(BPF_JMP | kind | BPF_K, k, yes, no)
}

fn stop(what: u32) -> sock_filter {
    code(BPF_RET | BPF_K, what, 0, 0)
}

fn code(code: u32, k: u32, jt: u8, jf: u8) -> sock_filter {
    sock_filter {
        code: code as u16,
        jt,
        jf,
        k,
    }
}
