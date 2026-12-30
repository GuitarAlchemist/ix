//! Control over a worker: which image runs, and what is left once it has answered.
#![cfg(target_os = "linux")]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use ix_coverage_shadow::worker::{Limits, Worker};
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

/// A copy of the test worker that plays `play`, and its hash.
fn program(play: &str) -> (PathBuf, String) {
    let mut bytes = std::fs::read(env!("CARGO_BIN_EXE_shadow-test-worker")).unwrap();
    bytes.extend_from_slice(b"\nplay:");
    bytes.extend_from_slice(play.as_bytes());
    let name = play.replace(' ', "-");
    let path = std::env::temp_dir().join(format!("ix-shadow-{}-{name}", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    (path, hash(&bytes))
}

fn worker(play: &str) -> Worker {
    let (path, sha256) = program(play);
    let w = Worker::load(&path, &sha256).unwrap();
    std::fs::remove_file(path).unwrap();
    w
}

fn run(play: &str, ms: u64) -> Result<Vec<u8>, String> {
    worker(play).run(&ARGS, REQUEST, limits(ms))
}

/// Processes whose command line holds `mark`.
fn alive(mark: &str) -> usize {
    let all = std::fs::read_dir("/proc").unwrap().flatten();
    all.filter(|e| {
        let line = std::fs::read(e.path().join("cmdline")).unwrap_or_default();
        line.windows(mark.len()).any(|w| w == mark.as_bytes())
    })
    .count()
}

#[test]
fn the_hashed_bytes_run_whatever_happens_to_their_path() {
    let (path, sha256) = program("good");
    let w = Worker::load(&path, &sha256).unwrap();
    assert_eq!(w.sha256(), sha256);
    // Another program takes the place of the first one, then nothing at all.
    std::fs::remove_file(&path).unwrap();
    std::fs::copy(program("silent").0, &path).unwrap();
    assert_eq!(w.run(&ARGS, REQUEST, limits(5000)), Ok(ANSWER.to_vec()));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(w.run(&ARGS, REQUEST, limits(5000)), Ok(ANSWER.to_vec()));
}

#[test]
fn only_the_expected_native_program_is_loaded() {
    let (path, sha256) = program("good twice");
    let refusal = |p: &PathBuf, s: &str| Worker::load(p, s).err().unwrap();
    assert!(refusal(&path, &"0".repeat(64)).contains("not the expected program"));
    assert!(refusal(&path, &sha256.to_uppercase()).contains("not the expected program"));
    std::fs::write(&path, "#!/bin/sh\necho\n").unwrap();
    assert!(refusal(&path, &hash(b"#!/bin/sh\necho\n")).contains("not a native program"));
    std::fs::remove_file(&path).unwrap();
    assert!(Worker::load(&path, &sha256).is_err());
}

#[test]
fn what_the_worker_leaves_is_killed_and_costs_the_proof() {
    for (play, mark) in [
        ("leave-a-child", "ix-shadow-mark-child"),
        ("leave-a-detached-one", "ix-shadow-mark-detached"),
    ] {
        let mark = format!("{mark}-{}", std::process::id());
        let e = run(&format!("{play} {mark}"), 5000).unwrap_err();
        assert!(e.contains("behind, now killed"), "{play}: {e}");
        assert_eq!(alive(&mark), 0, "{play}");
    }
}

#[test]
fn every_bad_end_is_an_error() {
    for (play, ms, why) in [
        ("sleep", 300, "time limit"),
        ("answer-then-sleep", 300, "time limit"),
        ("close-then-sleep", 300, "time limit"),
        ("endless", 5000, "output limit"),
        ("standard-error", 5000, "standard error"),
        ("eat-memory", 5000, "standard error"),
        ("exit-2", 5000, "ended with exit status: 2"),
        ("abort", 5000, "ended with signal"),
        ("write-a-file ix-shadow-file", 5000, "ended with signal"),
    ] {
        let start = Instant::now();
        let e = run(play, ms).unwrap_err();
        assert!(e.contains(why), "{play}: {e}");
        assert!(start.elapsed() < Duration::from_secs(10), "{play}");
    }
}

#[test]
fn it_sees_no_environment_and_gives_the_same_answer_every_time() {
    assert_eq!(run("see-environment", 5000), Ok(b"none".to_vec()));
    let w = worker("good again");
    for _ in 0..20 {
        assert_eq!(w.run(&ARGS, REQUEST, limits(5000)), Ok(ANSWER.to_vec()));
    }
}
