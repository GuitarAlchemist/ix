//! Control over a worker: which image runs, what it can do, and how long it can take.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ix_coverage_shadow::worker::{read_file, Limits, Worker, MAX_PROGRAM};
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

#[test]
fn the_hashed_bytes_run_whatever_happens_to_their_path() {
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
    let w = worker("sleep");
    let start = Instant::now();
    let stop = || start.elapsed() > Duration::from_millis(200);
    let e = w.run(&ARGS, REQUEST, limits(60_000), &stop).unwrap_err();
    assert!(e.contains("abandoned"), "{e}");
    assert!(start.elapsed() < Duration::from_secs(10));
}

#[test]
fn it_inherits_nothing_and_gives_the_same_answer_every_time() {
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
