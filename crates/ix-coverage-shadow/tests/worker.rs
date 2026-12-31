//! Control over a worker: which image runs, what it can do, and how long it can take.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::cell::Cell;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ix_coverage_shadow::skills::{batch, Ask, BatchArgs, Case};
use ix_coverage_shadow::worker::{none_left, read_file, Limits, Worker, MAX_PROGRAM};
use sha2::{Digest, Sha256};

const ARGS: [&str; 2] = ["ix-cover-v2", "lot"];
const REQUEST: &[u8] = b"summary 2 10 10 00\nsummary 0\n";
const ANSWER: &[u8] = b"ix-cover-v2 OK 2\n3 2 1 1 1\n0 0 0 0 0\n";

fn limits(ms: u64) -> Limits {
    Limits {
        time: Duration::from_millis(ms),
        output: 10_000,
        memory: 512 << 20,
    }
}

fn hash(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// A new path of ours.
fn place(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let id = std::process::id();
    std::env::temp_dir().join(format!("ix-shadow-{id}-{n}-{name}"))
}

/// A copy of the test worker that plays `play`, and its hash.
fn program(play: &str) -> (PathBuf, String) {
    let mut bytes = std::fs::read(env!("CARGO_BIN_EXE_shadow-test-worker")).unwrap();
    bytes.extend_from_slice(b"\nplay:");
    bytes.extend_from_slice(play.as_bytes());
    let path = place("program");
    std::fs::write(&path, &bytes).unwrap();
    (path, hash(&bytes))
}

fn worker(play: &str) -> Worker {
    let (path, sha256) = program(play);
    let w = Worker::load(&path, &sha256).unwrap();
    std::fs::remove_file(path).unwrap();
    w
}

fn ask(w: &Worker, ms: u64) -> Result<Vec<u8>, String> {
    w.run(&ARGS, REQUEST, limits(ms), &|| false)
}

fn run(play: &str, ms: u64) -> Result<Vec<u8>, String> {
    ask(&worker(play), ms)
}

/// Held by each test that launches: their looks are counted, and waiting for a turn is one more.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn the_hashed_bytes_run_whatever_happens_to_their_path() {
    let _alone = alone();
    let (path, sha256) = program("good");
    let w = Worker::load(&path, &sha256).unwrap();
    assert_eq!(w.sha256(), sha256);
    // Another program takes the place of the first one, then nothing at all.
    std::fs::remove_file(&path).unwrap();
    let (silent, _) = program("silent");
    std::fs::rename(silent, &path).unwrap();
    assert_eq!(ask(&w, 5000), Ok(ANSWER.to_vec()));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(ask(&w, 5000), Ok(ANSWER.to_vec()));
}

#[test]
fn only_the_expected_native_program_is_loaded() {
    let (path, sha256) = program("good");
    let refusal = |s: &str| Worker::load(&path, s).err().unwrap();
    assert!(refusal(&"0".repeat(64)).contains("not the expected program"));
    assert!(refusal(&sha256.to_uppercase()).contains("not the expected program"));
    let script = b"#!/bin/sh\necho\n";
    std::fs::write(&path, script).unwrap();
    assert!(refusal(&hash(script)).contains("not a native program"));
    // Grown without being filled: its size alone is enough.
    let file = std::fs::File::options().write(true).open(&path).unwrap();
    file.set_len(MAX_PROGRAM + 1).unwrap();
    assert!(refusal(&sha256).contains("larger than"));
    std::fs::remove_file(&path).unwrap();
    assert!(Worker::load(&path, &sha256).is_err());
}

#[test]
fn a_file_is_read_up_to_its_bound_and_nothing_else_is() {
    let p = place("bounded");
    std::fs::write(&p, "12345").unwrap();
    assert_eq!(read_file(&p, 5), Ok(b"12345".to_vec()));
    assert!(read_file(&p, 4).unwrap_err().contains("larger than 4"));
    std::fs::remove_file(p).unwrap();
    // No known size, and no end.
    for other in ["/dev/zero", "/tmp"] {
        assert!(read_file(other.as_ref(), 5)
            .unwrap_err()
            .contains("not a file"));
    }
    // Says it is empty, and is not.
    assert!(read_file("/proc/self/maps".as_ref(), 5)
        .unwrap_err()
        .contains("larger"));
}

/// Each is tried by a worker that would otherwise answer well.
#[test]
fn a_forbidden_act_kills_the_worker_and_changes_nothing() {
    let _alone = alone();
    let dir = place("victims");
    std::fs::create_dir(&dir).unwrap();
    let victim = dir.join("victim");
    for play in [
        "create",
        "create-while-reading",
        "write",
        "append",
        "truncate",
        "truncate-while-reading",
        "delete",
        "rename",
        "link",
        "make-directory",
        "change-mode",
        "connect",
        "send",
        "unix-socket",
        "ring",
        "write-elsewhere",
        "raise-a-limit",
        "signal-another",
        "share-an-output",
        "start-a-process",
        "start-a-thread",
        "become-another",
        "become-another-by-descriptor",
        "old-numbering",
    ] {
        let creates = play.starts_with("create");
        let target = if creates {
            dir.join("created")
        } else {
            std::fs::write(&victim, "whole").unwrap();
            victim.clone()
        };
        let e = run(&format!("{play} {}", target.display()), 5000).unwrap_err();
        assert!(e.contains("SIGSYS"), "{play}: {e}");
        assert_eq!(
            std::fs::read(&victim).unwrap_or_default(),
            if creates { "" } else { "whole" }.as_bytes(),
            "{play}"
        );
        let there = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(there, usize::from(!creates), "{play}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn every_bad_end_is_an_error() {
    let _alone = alone();
    for (play, ms, why) in [
        ("sleep", 300, "time limit"),
        ("answer-then-sleep", 300, "time limit"),
        ("close-then-sleep", 300, "time limit"),
        ("endless", 5000, "output limit"),
        ("standard-error", 5000, "standard error"),
        ("eat-memory", 5000, "ended with"),
        ("exit-2", 5000, "ended with exit status: 2"),
        ("abort", 5000, "ended with signal"),
    ] {
        let start = Instant::now();
        let e = run(play, ms).unwrap_err();
        assert!(e.contains(why), "{play}: {e}");
        assert!(start.elapsed() < Duration::from_secs(10), "{play}");
    }
}

#[test]
fn a_run_that_is_told_to_stop_stops_the_worker() {
    let _alone = alone();
    let w = worker("sleep");
    let start = Instant::now();
    let stop = || start.elapsed() > Duration::from_millis(200);
    let e = w.run(&ARGS, REQUEST, limits(60_000), &stop).unwrap_err();
    assert!(e.contains("abandoned"), "{e}");
    assert!(start.elapsed() < Duration::from_secs(10));
}

/// The processes that this thread launched and that are not reaped, with their state letter.
fn children() -> Vec<(u32, char)> {
    let all = std::fs::read_to_string("/proc/thread-self/children").unwrap();
    all.split_whitespace()
        .map(|pid| {
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
            let state = stat.rsplit(") ").next().unwrap().chars().next().unwrap();
            (pid.parse().unwrap(), state)
        })
        .collect()
}

/// Bytes sent to `pid` that it has not read.
fn unread(pid: u32) -> i32 {
    let input = std::fs::File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(format!("/proc/{pid}/fd/0"))
        .unwrap();
    let mut n = -1;
    // SAFETY: a question on a descriptor that `input` owns, answered in `n`.
    assert_eq!(
        unsafe { libc::ioctl(input.as_raw_fd(), libc::FIONREAD, &mut n) },
        0
    );
    n
}

/// Abandoned at its first look, at its second, and so on, until a run gets through.
#[test]
fn a_stop_is_obeyed_before_the_launch_before_the_input_and_before_the_answer() {
    let _alone = alone();
    let w = worker("ignore-input");
    for last in 1.. {
        let looks = Cell::new(0);
        let stop = || {
            looks.set(looks.get() + 1);
            match looks.get() {
                1 => assert_eq!(children(), [], "looks before the launch"),
                2 => assert_eq!(unread(children()[0].0), 0, "looks before the input"),
                _ => {}
            }
            looks.get() == last
        };
        let answer = w.run(&ARGS, REQUEST, limits(5000), &stop);
        assert_eq!(children(), [], "nothing is left");
        if looks.get() < last {
            assert_eq!(answer, Ok(b"nothing\n".to_vec()));
            assert!(last > 5, "launch, input, and each of three things back");
            return;
        }
        assert!(answer.unwrap_err().contains("abandoned"));
        assert_eq!(looks.get(), last, "not asked again");
    }
}

/// The answer is there, whole and right, and its worker has ended. It still comes too late.
#[test]
fn an_answer_that_is_ready_is_not_used_after_a_stop_or_the_deadline() {
    let _alone = alone();
    let w = worker("good");
    for (abandoned, why) in [(true, "abandoned"), (false, "time limit")] {
        let looks = Cell::new(0);
        let stop = || {
            looks.set(looks.get() + 1);
            if looks.get() < 3 {
                return false;
            }
            while children()[0].1 != 'Z' {
                std::thread::sleep(Duration::from_millis(1));
            }
            if !abandoned {
                std::thread::sleep(Duration::from_millis(1000));
            }
            abandoned
        };
        let e = w.run(&ARGS, REQUEST, limits(1000), &stop).unwrap_err();
        assert!(e.contains(why), "{e}");
        assert_eq!(looks.get(), 3);
    }
    assert!(none_left());
}

/// Whenever a batch is abandoned, no file appears after that look and no worker is left.
#[test]
fn a_batch_writes_nothing_more_once_it_is_stopped() {
    let _alone = alone();
    let (path, sha256) = program("good");
    let case = |id: &str| Case {
        id: id.into(),
        catalog: vec![1],
        firings: r#"{"exemplars": [], "fired": {}}"#.into(),
    };
    for last in 1.. {
        let dir = place("batch");
        std::fs::create_dir(&dir).unwrap();
        let files = || std::fs::read_dir(&dir).unwrap().count();
        let args = BatchArgs {
            batch: 1,
            run_dir: dir.to_str().unwrap().into(),
            worker: Some(Ask {
                program: path.to_str().unwrap().into(),
                sha256: sha256.clone(),
                time_ms: 5000,
            }),
            cases: vec![case("a"), case("b")],
        };
        let (looks, seen) = (Cell::new(0), Cell::new(0));
        let stop = || {
            looks.set(looks.get() + 1);
            if looks.get() == last {
                seen.set(files());
            }
            looks.get() >= last
        };
        let done = batch(args, Duration::from_secs(30), &stop);
        let wrote = files();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(children(), []);
        if looks.get() < last {
            assert_eq!((done.unwrap().proof.verdict.as_str(), wrote), ("agree", 3));
            assert!(last > 10, "cases, files, launch, input, answer, end");
            break;
        }
        assert!(done.unwrap_err().contains("abandoned"), "look {last}");
        assert_eq!(wrote, seen.get(), "look {last}");
    }
    std::fs::remove_file(path).unwrap();
}

/// A pipe with nobody at its other end, under the name of a file.
#[test]
fn a_pipe_is_refused_and_not_waited_for() {
    let p = place("pipe");
    let name = std::ffi::CString::new(p.to_str().unwrap()).unwrap();
    // SAFETY: a terminated string that outlives the call.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let (send, receive) = std::sync::mpsc::channel();
    let other = p.clone();
    std::thread::spawn(move || send.send(read_file(&other, 5)));
    let read = receive.recv_timeout(Duration::from_secs(10));
    std::fs::remove_file(p).unwrap();
    assert!(read
        .expect("not waited for")
        .unwrap_err()
        .contains("not a file"));
}

#[test]
fn it_inherits_nothing_and_gives_the_same_answer_every_time() {
    let _alone = alone();
    assert_eq!(run("see-environment", 5000), Ok(b"none".to_vec()));
    // Open here, and without the flag that closes it in a new program.
    let ours = std::fs::File::open("/dev/null").unwrap();
    let fd = std::os::fd::AsRawFd::as_raw_fd(&ours);
    // SAFETY: a call on a descriptor that `ours` owns.
    assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFD, 0) }, 0);
    assert_eq!(run("see-descriptors", 5000), Ok(b"[0, 1, 2]".to_vec()));
    let w = worker("good");
    for _ in 0..20 {
        assert_eq!(ask(&w, 5000), Ok(ANSWER.to_vec()));
    }
}

/// Two callers at once: the second waits for its turn, and gives it up when it is told to stop.
#[test]
fn a_run_that_waits_for_its_turn_can_be_stopped() {
    let _alone = alone();
    let (first, second) = (worker("sleep"), worker("good"));
    let (started, over) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        s.spawn(|| {
            let stop = || {
                started.store(children().len(), Ordering::SeqCst);
                over.load(Ordering::SeqCst) == 1
            };
            let e = first
                .run(&ARGS, REQUEST, limits(60_000), &stop)
                .unwrap_err();
            assert!(e.contains("abandoned"), "{e}");
        });
        while started.load(Ordering::SeqCst) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let looks = Cell::new(0);
        let stop = || {
            looks.set(looks.get() + 1);
            looks.get() == 3
        };
        let e = second.run(&ARGS, REQUEST, limits(5000), &stop).unwrap_err();
        over.store(1, Ordering::SeqCst);
        assert!(e.contains("abandoned"), "{e}");
        assert_eq!((looks.get(), children()), (3, vec![]));
    });
    assert!(none_left());
}
