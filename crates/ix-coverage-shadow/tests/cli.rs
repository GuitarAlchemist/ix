//! The whole path: command line, the pipeline of IX, conclusion on disk.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

struct Place(PathBuf);
impl Place {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ix-shadow-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn write(&self, name: &str, v: impl ToString) -> PathBuf {
        std::fs::write(self.at(name), v.to_string()).unwrap();
        self.at(name)
    }
    /// The conclusion of run `name`.
    fn outcome(&self, name: &str) -> Value {
        let text = std::fs::read_to_string(self.at(name).join("outcome.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    }
}
impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn shadow(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_ix-coverage-shadow"))
        .args(args)
        .output()
        .unwrap();
    let text = |b| String::from_utf8(b).unwrap();
    (o.status.code().unwrap(), text(o.stdout), text(o.stderr))
}

fn compare(input: &Path, out: &Path, more: &[&str]) -> (i32, String, String) {
    let mut args = vec!["compare", "--input", input.to_str().unwrap()];
    args.extend(["--out", out.to_str().unwrap()]);
    args.extend(more);
    shadow(&args)
}

fn firings(exemplars: &[&str], fired: Value) -> String {
    let all = exemplars
        .iter()
        .map(|e| json!({"id": e, "description": "", "kind": ""}));
    json!({"exemplars": all.collect::<Vec<_>>(), "fired": fired}).to_string()
}

/// `n` cases that differ, over more than one batch when `n` is above 4096.
fn cases(n: usize) -> Value {
    let one = |i: usize| {
        let hits = |k: usize| match (i >> k) & 3 {
            0 => json!([]),
            1 => json!(["a"]),
            2 => json!(["b"]),
            _ => json!(["b", "a"]),
        };
        let f = firings(
            &["a", "b", "c"],
            json!({"1": hits(0), "2": hits(2), "30": hits(4)}),
        );
        json!({"id": format!("case {i}"), "catalog": [30, 1, 2], "firings": f})
    };
    json!({"cases": (0..n).map(one).collect::<Vec<_>>()})
}

#[test]
fn without_a_worker_ix_counts_and_nothing_is_launched() {
    let p = Place::new("off");
    let (code, out, _) = compare(&p.write("in.json", cases(3)), &p.at("run"), &[]);
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v, p.outcome("run"));
    assert_eq!(
        (&v["authority"], &v["verdict"], &v["cases"]),
        (&json!("rust"), &json!("off"), &json!(3))
    );
    let rust = std::fs::read_to_string(p.at("run").join("batch-1.rust.txt")).unwrap();
    // Catalog order 30, 1, 2: empty rows are orphans, and only non-empty equal rows are a pair.
    assert_eq!(rust, "ix-cover-v2 OK 3\n3 3 3 3 0\n3 3 2 2 0\n3 3 2 2 0\n");
    assert!(!p.at("run").join("batch-1.worker.txt").exists());
}

#[test]
fn a_directory_serves_one_run() {
    let p = Place::new("once");
    let input = p.write("in.json", cases(2));
    assert_eq!(compare(&input, &p.at("run"), &[]).0, 0);
    let kept = p.outcome("run");
    let (code, _, err) = compare(&input, &p.at("run"), &[]);
    assert!(code == 3 && err.contains("is taken"), "{err}");
    let run = p.at("run");
    let abandon = ["abandon", "--reason", "x", "--out", run.to_str().unwrap()];
    assert_eq!(shadow(&abandon).0, 3);
    assert_eq!(p.outcome("run"), kept);
}

#[test]
fn a_run_that_died_stays_closed_and_is_abandoned_by_hand() {
    let p = Place::new("died");
    let input = p.write("in.json", cases(2));
    // What a run killed before its conclusion leaves.
    std::fs::create_dir(p.at("run")).unwrap();
    p.write("run/claim.json", "{}");
    assert_eq!(compare(&input, &p.at("run"), &[]).0, 3);
    let run = p.at("run");
    let abandon = [
        "abandon",
        "--reason",
        "power cut",
        "--out",
        run.to_str().unwrap(),
    ];
    assert_eq!(shadow(&abandon).0, 0);
    assert_eq!(
        p.outcome("run"),
        json!({"verdict": "abandoned", "reason": "power cut"})
    );
    assert_eq!(compare(&input, &p.at("run"), &[]).0, 3, "not freed");
    assert_eq!(compare(&input, &p.at("other"), &[]).0, 0);
}

#[test]
fn an_input_that_would_lose_data_gives_no_result() {
    let p = Place::new("bad");
    let one = |f: &str| json!({"cases": [{"id": "x", "catalog": [1], "firings": f}]}).to_string();
    let ok = firings(&["a"], json!({"1": ["a"]}));
    let twice = cases(1)["cases"][0].clone();
    for (i, (text, why, claimed)) in [
        (
            one(&ok.replace("\"1\":", "\"1\":[],\"1\":")),
            "repeated",
            true,
        ),
        (one(&ok.replace("[\"a\"]", "[\"a\",\"a\"]")), "twice", true),
        (
            one(&ok.replace("[\"a\"]", "[\"z\"]")),
            "UnknownExemplar",
            true,
        ),
        (
            one(&ok.replace("\"1\":", "\"2\":")),
            "UnknownInvariant",
            true,
        ),
        (one("{"), "EOF", true),
        (
            one(&ok).replacen("\"id\"", "\"id\":\"y\",\"id\"", 1),
            "repeated",
            false,
        ),
        (
            one(&ok).replacen("\"id\"", "\"more\":1,\"id\"", 1),
            "unknown field",
            false,
        ),
        (
            json!({"cases": [twice, twice]}).to_string(),
            "appears twice",
            false,
        ),
        (json!({"cases": []}).to_string(), "no case", false),
    ]
    .into_iter()
    .enumerate()
    {
        let run = format!("run-{i}");
        let (code, _, err) = compare(&p.write("in.json", text), &p.at(&run), &[]);
        assert!(code == 3 && err.contains(why), "{why}: {err}");
        assert_eq!(p.at(&run).exists(), claimed, "{why}");
        if claimed {
            assert_eq!(p.outcome(&run)["verdict"], "no result");
        }
    }
}

/// Where a worker cannot be controlled, it is not launched. The counts of IX are given all the same.
#[cfg(not(target_os = "linux"))]
#[test]
fn a_worker_is_refused_here() {
    let p = Place::new("refused");
    let w = env!("CARGO_BIN_EXE_shadow-test-worker");
    let more = ["--worker", w, "--worker-sha256", "0"];
    let (code, out, _) = compare(&p.write("in.json", cases(2)), &p.at("run"), &more);
    assert_eq!(code, 2);
    assert!(
        out.contains("not launched") && out.contains("\"rust\""),
        "{out}"
    );
    assert!(p.at("run").join("batch-1.rust.txt").exists());
    assert!(!p.at("run").join("batch-1.worker.txt").exists());
}

#[cfg(target_os = "linux")]
mod with_a_worker {
    use super::*;
    use sha2::{Digest, Sha256};

    fn hash(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The options that name a worker which plays `play`.
    fn worker(p: &Place, play: &str) -> [String; 4] {
        let mut bytes = std::fs::read(env!("CARGO_BIN_EXE_shadow-test-worker")).unwrap();
        bytes.extend_from_slice(format!("\nplay:{play}").as_bytes());
        std::fs::write(p.at(play), &bytes).unwrap();
        let program = p.at(play).to_str().unwrap().to_string();
        [
            "--worker".into(),
            program,
            "--worker-sha256".into(),
            hash(&bytes),
        ]
    }

    fn ask(p: &Place, play: &str, input: &Path, run: &str, ms: &str) -> (i32, Value) {
        let named = worker(p, play);
        let mut more: Vec<&str> = named.iter().map(String::as_str).collect();
        more.extend(["--worker-time-ms", ms]);
        let (code, out, err) = compare(input, &p.at(run), &more);
        let v = serde_json::from_str(&out).unwrap_or_else(|_| panic!("{err}"));
        (code, v)
    }

    /// The state letter and the parent of each process, by id.
    fn processes() -> Vec<(u32, char, u32)> {
        let all = std::fs::read_dir("/proc").unwrap().flatten();
        all.filter_map(|e| {
            let stat = std::fs::read_to_string(e.path().join("stat")).ok()?;
            let mut rest = stat.rsplit(") ").next()?.split(' ');
            let pid = e.file_name().to_str()?.parse().ok()?;
            Some((
                pid,
                rest.next()?.chars().next()?,
                rest.next()?.parse().ok()?,
            ))
        })
        .collect()
    }

    /// Repeat `f` until it gives something, for ten seconds at most.
    fn wait<T>(f: impl Fn() -> Option<T>) -> T {
        for _ in 0..1000 {
            if let Some(t) = f() {
                return t;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("nothing after ten seconds");
    }

    #[test]
    fn killed_while_the_worker_runs() {
        let p = Place::new("killed");
        let input = p.write("in.json", cases(2));
        let run = p.at("run");
        let paths = [
            "--input",
            input.to_str().unwrap(),
            "--out",
            run.to_str().unwrap(),
        ];
        let mut shadow_process = Command::new(env!("CARGO_BIN_EXE_ix-coverage-shadow"))
            .arg("compare")
            .args(paths)
            .args(worker(&p, "sleep"))
            .args(["--worker-time-ms", "60000"])
            .spawn()
            .unwrap();
        let of = shadow_process.id();
        let child = |(pid, _, parent)| (parent == of).then_some(pid);
        let worker = wait(|| processes().into_iter().find_map(child));
        shadow_process.kill().unwrap();
        shadow_process.wait().unwrap();
        // The worker goes with it, and the claim stays without a conclusion.
        wait(|| {
            let alive = |(pid, state, _): &(u32, char, u32)| *pid == worker && *state != 'Z';
            (!processes().iter().any(alive)).then_some(())
        });
        assert!(run.join("claim.json").exists() && !run.join("outcome.json").exists());
        assert_eq!(compare(&input, &run, &[]).0, 3, "not taken up again");
        let abandon = [
            "abandon",
            "--reason",
            "killed",
            "--out",
            run.to_str().unwrap(),
        ];
        assert_eq!(shadow(&abandon).0, 0);
    }

    #[test]
    fn an_independent_worker_agrees_over_several_batches() {
        let p = Place::new("agree");
        let input = p.write("in.json", cases(4100));
        let (code, v) = ask(&p, "good", &input, "run", "20000");
        assert_eq!(
            (code, &v["verdict"], &v["cases"]),
            (0, &json!("agree"), &json!(4100))
        );
        assert_eq!(v["batches"].as_array().unwrap().len(), 2);
        for b in ["batch-1", "batch-2"] {
            let read = |k: &str| std::fs::read(p.at("run").join(format!("{b}.{k}.txt"))).unwrap();
            assert_eq!(read("rust"), read("worker"));
        }
        let program = std::fs::read(p.at("good")).unwrap();
        assert_eq!(v["worker_sha256"], json!(hash(&program)));
        assert_eq!(
            v["input_sha256"],
            json!(hash(&std::fs::read(&input).unwrap()))
        );
        // Same input, same worker, another directory: the same conclusion, launched again.
        assert_eq!(ask(&p, "good", &input, "again", "20000"), (0, v));
    }

    #[test]
    fn a_bad_worker_costs_the_proof_and_never_the_result() {
        let p = Place::new("bad-worker");
        let input = p.write("in.json", cases(40));
        compare(&input, &p.at("alone"), &[]);
        let rust = |run: &str| std::fs::read(p.at(run).join("batch-1.rust.txt")).unwrap();
        for (play, why) in [
            ("wrong-digit", "differ"),
            ("no-newline", "differ"),
            ("silent", "differ"),
            ("ignore-input", "differ"),
            ("sleep", "time limit"),
            ("standard-error", "standard error"),
            ("exit-2", "ended with"),
            ("leave-a-detached-one", "behind"),
        ] {
            let (code, v) = ask(&p, play, &input, &format!("run-{play}"), "1500");
            assert_eq!((code, &v["verdict"]), (2, &json!("refused")), "{play}");
            let cause = v["batches"][0]["proof"]["cause"].as_str().unwrap();
            assert!(cause.contains(why), "{play}: {cause}");
            assert_eq!(rust(&format!("run-{play}")), rust("alone"), "{play}");
        }
    }

    #[test]
    fn another_program_than_the_reviewed_one_is_not_launched() {
        let p = Place::new("other");
        let w = env!("CARGO_BIN_EXE_shadow-test-worker");
        let zero = "0".repeat(64);
        let more = ["--worker", w, "--worker-sha256", &zero];
        let (code, out, _) = compare(&p.write("in.json", cases(2)), &p.at("run"), &more);
        assert!(
            code == 2 && out.contains("not the expected program"),
            "{out}"
        );
        // A worker without its hash is not accepted at all.
        assert_eq!(compare(&p.at("in.json"), &p.at("x"), &["--worker", w]).0, 2);
        assert!(!p.at("x").exists());
    }
}
