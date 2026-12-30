//! The whole path: command line, the pipeline of IX, conclusion on disk.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use sha2::Digest;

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
        "--wait-ms",
        "50",
    ];
    // A dead run cannot say that it stopped, and nobody says it in its place.
    for _ in 0..2 {
        let (code, out, _) = shadow(&abandon);
        assert!(code == 4 && out.contains("stop pending"), "{out}");
    }
    let again = ["abandon", "--reason", "other", "--wait-ms", "0", "--out"];
    assert_eq!(
        shadow(&[&again[..], &[run.to_str().unwrap()]].concat()).0,
        4
    );
    assert_eq!(
        p.outcome("run"),
        json!({"verdict": "abandoned", "reason": "power cut"})
    );
    assert!(!run.join("stopped.json").exists());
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
        (json!({"cases": []}).to_string(), "0 cases", false),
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

#[test]
fn what_is_too_large_is_refused_before_it_costs() {
    let p = Place::new("large");
    let names: Vec<String> = (0..65).map(|i| format!("e{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let one = |id: usize, rows: u32, columns: usize| {
        let f = firings(&names[..columns], json!({}));
        json!({"id": id.to_string(), "catalog": (0..rows).collect::<Vec<_>>(), "firings": f})
    };
    let many = |n: usize| (0..n).map(|i| one(i, 128, 64)).collect::<Vec<_>>();
    for (i, (cases, why)) in [
        (vec![one(0, 129, 1)], "129 rows"),
        (vec![one(0, 1, 65)], "65 columns"),
        // 64 of the largest make 2^26.
        (many(65), "too much work"),
    ]
    .into_iter()
    .enumerate()
    {
        let input = p.write("in.json", json!({ "cases": cases }));
        let (code, _, err) = compare(&input, &p.at(&format!("run-{i}")), &[]);
        assert!(code == 3 && err.contains(why), "{why}: {err}");
    }
    let input = p.write("in.json", json!({"cases": many(64)}));
    assert_eq!(compare(&input, &p.at("fits"), &[]).0, 0);
    let small: Vec<Value> = (0..65_537).map(|i| one(i, 0, 0)).collect();
    let too_many = p.write("many.json", json!({ "cases": small }));
    let (code, _, err) = compare(&too_many, &p.at("never"), &[]);
    assert!(code == 3 && err.contains("65537 cases"), "{err}");
    let long = ["--worker", "x", "--worker-sha256", "0", "--worker-time-ms"];
    let (code, _, err) = compare(&input, &p.at("never"), &[&long[..], &["60001"]].concat());
    assert!(code == 3 && err.contains("60000 ms at most"), "{err}");
    let file = std::fs::File::options().write(true).open(&input).unwrap();
    file.set_len((16 << 20) + 1).unwrap();
    let (code, _, err) = compare(&input, &p.at("never"), &[]);
    assert!(code == 3 && err.contains("larger than") && !p.at("never").exists());
}

fn verify(input: &Path, out: &Path) -> (i32, String, String) {
    let paths = [
        "--input",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ];
    shadow(&[&["verify"], &paths[..]].concat())
}

/// `outcome.json` is read-only, which stops an accident and not its owner.
fn rewrite(file: &Path, change: impl Fn(String) -> String) {
    let before = std::fs::read_to_string(file).unwrap();
    let after = change(before.clone());
    assert_ne!(before, after);
    std::fs::remove_file(file)
        .or_else(|_| {
            let mut p = std::fs::metadata(file)?.permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            p.set_readonly(false);
            std::fs::set_permissions(file, p)?;
            std::fs::remove_file(file)
        })
        .unwrap();
    std::fs::write(file, after).unwrap();
}

#[test]
fn a_run_is_checked_again_from_its_raw_files() {
    let p = Place::new("verify");
    let input = p.write("in.json", cases(300));
    let fresh = |name: &str| {
        assert_eq!(compare(&input, &p.at(name), &[]).0, 0);
        p.at(name)
    };
    let (code, out, err) = verify(&input, &fresh("whole"));
    assert_eq!(code, 0, "{err}");
    let expected = json!({"verified": true, "verdict": "off", "cases": 300});
    assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), expected);

    let other = p.write("other.json", cases(299));
    assert!(verify(&other, &p.at("whole"))
        .2
        .contains("not for its cases"));
    for (i, (file, from, to, why)) in [
        ("batch-1.rust.txt", "3 3 3 3 0", "3 3 3 3 1", "counts of IX"),
        (
            "batch-1.request.txt",
            "summary 3 000",
            "summary 3 001",
            "the request",
        ),
        ("outcome.json", "\"off\"", "\"agree\"", "verdict"),
        (
            "outcome.json",
            "\n  \"cases\": 300",
            "\n  \"cases\": 301",
            "does not follow",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let run = fresh(&format!("run-{i}"));
        rewrite(&run.join(file), |t| t.replace(from, to));
        let (code, _, err) = verify(&input, &run);
        assert!(code == 3 && err.contains(why), "{file}: {err}");
    }
    let run = fresh("claimed-for-another");
    rewrite(&run.join("claim.json"), |t| t.replace("null", "\"0\""));
    assert!(verify(&input, &run).2.contains("not for this run"));
    let run = fresh("more");
    std::fs::write(run.join("batch-2.rust.txt"), "").unwrap();
    assert!(verify(&input, &run).2.contains("not part of the run"));
    // Neither a dead run nor a failed one passes.
    std::fs::create_dir(p.at("dead")).unwrap();
    assert_eq!(verify(&input, &p.at("dead")).0, 3);
}

/// A complete record made by hand for `cases`, without any run: every file and hash is right.
fn forge(p: &Place, name: &str, cases: &Value) -> (PathBuf, PathBuf) {
    let hash = |text: &str| -> String {
        let digest = sha2::Sha256::digest(text.as_bytes());
        digest.iter().map(|b| format!("{b:02x}")).collect()
    };
    let input = p.write(&format!("{name}.json"), json!({ "cases": cases }));
    let (mut request, mut counts) = (String::new(), String::new());
    let all = cases.as_array().unwrap();
    for case in all {
        let f: Value = serde_json::from_str(case["firings"].as_str().unwrap()).unwrap();
        let exemplars = f["exemplars"].as_array().unwrap();
        let row = |id: &Value| -> String {
            let hits = f["fired"][id.to_string()].as_array();
            let hit = |e: &Value| hits.is_some_and(|h| h.contains(&e["id"]));
            let digit = |e| if hit(e) { '1' } else { '0' };
            exemplars.iter().map(digit).collect()
        };
        let rows: Vec<String> = case["catalog"]
            .as_array()
            .unwrap()
            .iter()
            .map(row)
            .collect();
        let columns = exemplars.len();
        request += &format!("summary {columns} {}\n", rows.join(" "));
        let empty = rows.iter().filter(|r| !r.contains('1')).count();
        let gap = |&c: &usize| rows.iter().all(|r| r.as_bytes()[c] == b'0');
        let gaps = (0..columns).filter(gap).count();
        let same = |i: usize| rows[i + 1..].iter().filter(|r| **r == rows[i]).count();
        let full = |i: &usize| rows[*i].contains('1');
        let pairs: usize = (0..rows.len()).filter(full).map(same).sum();
        counts += &format!("{} {columns} {empty} {gaps} {pairs}\n", rows.len());
    }
    let rust = format!("ix-cover-v2 OK {}\n{counts}", all.len());
    let mut outcome = json!({
        "authority": "rust",
        "input_sha256": hash(&std::fs::read_to_string(&input).unwrap()),
        "worker_sha256": null,
    });
    let run = p.at(&format!("forged-{name}"));
    std::fs::create_dir(&run).unwrap();
    std::fs::write(run.join("claim.json"), outcome.to_string()).unwrap();
    outcome["verdict"] = json!("off");
    outcome["cases"] = json!(all.len());
    outcome["batches"] = json!([{
        "of": {"batch": 1, "cases": all.len(), "cases_sha256": hash(&cases.to_string())},
        "rust_sha256": hash(&rust),
        "proof": {
            "verdict": "off",
            "cause": null,
            "request_sha256": hash(&request),
            "answer_sha256": null,
        },
    }]);
    std::fs::write(run.join("batch-1.request.txt"), request).unwrap();
    std::fs::write(run.join("batch-1.rust.txt"), rust).unwrap();
    std::fs::write(run.join("outcome.json"), outcome.to_string()).unwrap();
    (input, run)
}

/// What `compare` refuses, `verify` refuses for the same reason, however coherent the record is.
#[test]
fn a_record_for_a_case_that_no_run_accepts_is_refused() {
    let p = Place::new("forged");
    let case = |id: usize, catalog: Value, firings: String| json!({"id": id.to_string(), "catalog": catalog, "firings": firings});
    let names: Vec<String> = (0..65).map(|i| format!("e{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let large = |id, rows: u32, columns: usize| {
        let catalog = json!((0..rows).collect::<Vec<_>>());
        case(id, catalog, firings(&names[..columns], json!({})))
    };
    let ab = |fired: Value| firings(&["a", "b"], fired);

    // The forger is good: a case that a run accepts does pass, and it gives what the run gives.
    let good = json!([case(
        0,
        json!([1, 2, 3]),
        ab(json!({"1": ["a"], "3": ["a"]}))
    )]);
    let (input, run) = forge(&p, "good", &good);
    let (code, _, err) = verify(&input, &run);
    assert_eq!(code, 0, "{err}");
    assert_eq!(compare(&input, &p.at("good"), &[]).0, 0);
    assert_eq!(p.outcome("good"), p.outcome("forged-good"));

    let hit = ab(json!({"1": ["a"]}));
    for (i, (cases, why)) in [
        (
            vec![case(0, json!([1]), ab(json!({"1": ["a", "z"]})))],
            "UnknownExemplar",
        ),
        (
            vec![case(0, json!([1]), ab(json!({"1": ["a"], "9": ["b"]})))],
            "UnknownInvariant",
        ),
        (
            vec![case(0, json!([1, 1]), hit.clone())],
            "DuplicateInvariant",
        ),
        (
            vec![case(0, json!([1]), hit.replace("\"b\"", "\"a\""))],
            "DuplicateExemplar",
        ),
        (
            vec![case(0, json!([1]), ab(json!({"1": ["a", "a"]})))],
            "twice",
        ),
        (
            vec![case(0, json!([1]), hit.replace("\"1\"", "\"01\""))],
            "not canonical",
        ),
        (
            vec![case(0, json!([1]), hit.replacen('{', "{\"more\":1,", 1))],
            "unknown field",
        ),
        (vec![large(0, 129, 1)], "129 rows"),
        (vec![large(0, 1, 65)], "65 columns"),
        (
            (0..65).map(|i| large(i, 128, 64)).collect(),
            "too much work",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (input, run) = forge(&p, &i.to_string(), &json!(cases));
        let (code, _, refused) = verify(&input, &run);
        assert!(
            code == 3 && refused.contains(why),
            "verify, {why}: {refused}"
        );
        let (code, _, err) = compare(&input, &p.at(&format!("run-{i}")), &[]);
        assert!(code == 3 && err.contains(why), "compare, {why}: {err}");
    }
}

/// Where a worker cannot be controlled, it is not launched. The counts of IX are given all the same.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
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

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod with_a_worker {
    use super::*;
    use sha2::Sha256;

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
    fn wait<T>(mut f: impl FnMut() -> Option<T>) -> T {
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
        assert_eq!(shadow(&[&abandon[..], &["--wait-ms", "50"]].concat()).0, 4);
    }

    #[test]
    fn abandoned_while_the_worker_runs() {
        let p = Place::new("live");
        let input = p.write("in.json", cases(2));
        let run = p.at("run");
        let mut running = Command::new(env!("CARGO_BIN_EXE_ix-coverage-shadow"))
            .args(["compare", "--input", input.to_str().unwrap()])
            .args(["--out", run.to_str().unwrap()])
            .args(worker(&p, "sleep"))
            .args(["--worker-time-ms", "60000"])
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let of = running.id();
        let child = |(pid, _, parent)| (parent == of).then_some(pid);
        let worker = wait(|| processes().into_iter().find_map(child));
        let abandon = [
            "abandon",
            "--reason",
            "enough",
            "--out",
            run.to_str().unwrap(),
        ];
        // As long as the run cannot act, its worker is there and nobody says otherwise.
        let signal = |s| {
            // SAFETY: a signal to a process that `running` has not reaped.
            assert_eq!(unsafe { libc::kill(of as i32, s) }, 0);
        };
        signal(libc::SIGSTOP);
        let (code, out, _) = shadow(&[&abandon[..], &["--wait-ms", "200"]].concat());
        assert!(code == 4 && out.contains("stop pending"), "{out}");
        assert!(processes().iter().any(|(pid, _, _)| *pid == worker));
        signal(libc::SIGCONT);
        // Once it says that it has stopped, its worker is gone. That is long before the worker's end.
        let (code, out, err) = shadow(&abandon);
        assert!(code == 0 && out.contains("and stopped"), "{out}{err}");
        assert!(!processes().iter().any(|(pid, _, _)| *pid == worker));
        let files = || {
            let all = std::fs::read_dir(&run).unwrap().flatten();
            let mut all: Vec<_> = all.map(|e| e.file_name()).collect();
            all.sort();
            all
        };
        let then = files();
        let status = wait(|| running.try_wait().unwrap());
        assert_eq!(status.code(), Some(3));
        assert_eq!(files(), then, "it wrote nothing after saying so");
        assert!(!run.join("batch-1.worker.txt").exists());
        assert_eq!(p.outcome("run")["reason"], "enough");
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
        assert_eq!(verify(&input, &p.at("run")).0, 0);
        let program = std::fs::read(p.at("good")).unwrap();
        assert_eq!(v["worker_sha256"], json!(hash(&program)));
        assert_eq!(
            v["input_sha256"],
            json!(hash(&std::fs::read(&input).unwrap()))
        );
        // Same input, same worker, another directory: the same conclusion, launched again.
        assert_eq!(ask(&p, "good", &input, "again", "20000"), (0, v));
        rewrite(&p.at("again").join("outcome.json"), |t| {
            t.replace("\"answer_sha256\": \"", "\"answer_sha256\": \"0")
        });
        let (code, _, err) = verify(&input, &p.at("again"));
        assert!(code == 3 && err.contains("answer kept"), "{err}");
        // An agreement with no program in particular.
        for file in ["claim.json", "outcome.json"] {
            let named = hash(&program);
            rewrite(&p.at("run").join(file), |t| t.replace(&named, "some"));
        }
        let (code, _, err) = verify(&input, &p.at("run"));
        assert!(code == 3 && err.contains("answer kept"), "{err}");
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
            ("start-a-process", "SIGSYS"),
        ] {
            let (code, v) = ask(&p, play, &input, &format!("run-{play}"), "1500");
            assert_eq!((code, &v["verdict"]), (2, &json!("refused")), "{play}");
            let cause = v["batches"][0]["proof"]["cause"].as_str().unwrap();
            assert!(cause.contains(why), "{play}: {cause}");
            assert_eq!(rust(&format!("run-{play}")), rust("alone"), "{play}");
            // The refusal itself holds; made into an agreement, it does not.
            let run = p.at(&format!("run-{play}"));
            assert_eq!(verify(&input, &run).0, 0, "{play}");
            rewrite(&run.join("outcome.json"), |t| {
                let mut v: Value = serde_json::from_str(&t).unwrap();
                v["verdict"] = json!("agree");
                v["batches"][0]["proof"]["verdict"] = json!("agree");
                v["batches"][0]["proof"]["cause"] = Value::Null;
                v.to_string()
            });
            assert_eq!(verify(&input, &run).0, 3, "{play}");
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
