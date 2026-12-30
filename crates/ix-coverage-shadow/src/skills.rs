//! The two pipeline skills. They hold no state: everything comes in their arguments.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use ix_invariant_coverage::{Invariant, InvariantStatus};
use ix_registry::linkme::{self, distributed_slice};
use ix_registry::{ToolDescriptor, ToolError, ToolFn, IX_TOOLS};
use ix_types::Value as Slot;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::firings::{read_firings, strict_matrix};
use crate::run_dir::RunDir;
use crate::sha256;
use crate::worker::{Limits, Worker};

pub const BATCH_SKILL: &str = "coverage_shadow.batch";
pub const SUMMARY_SKILL: &str = "coverage_shadow.summary";

/// Most rows and columns of one case. The protocol of the worker has the same.
pub const MAX_ROWS: usize = 128;
pub const MAX_COLUMNS: usize = 64;

/// Bounds of what IX computes for one batch, next to those of the worker: digits compared, and time,
/// looked at before each case.
const MAX_WORK: usize = 1 << 26;
const MAX_TIME: Duration = Duration::from_secs(30);

/// A question for the matrix. `firings` is the raw JSON text, so that nothing is lost before the
/// strict reader sees it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub id: String,
    pub catalog: Vec<u32>,
    pub firings: String,
}

/// Which program to ask, and how long it may take.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ask {
    pub program: String,
    pub sha256: String,
    pub time_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchArgs {
    pub batch: u32,
    pub run_dir: String,
    pub worker: Option<Ask>,
    pub cases: Vec<Case>,
}

/// What the plan announced of a batch, before anything ran.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expected {
    pub batch: u32,
    pub cases: usize,
    pub cases_sha256: String,
}

impl Expected {
    pub fn of(batch: u32, cases: &[Case]) -> Self {
        let text = json!(cases).to_string();
        Self {
            batch,
            cases: cases.len(),
            cases_sha256: sha256(text.as_bytes()),
        }
    }
}

/// What a batch gave. `proof` is all that depends on the worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchResult {
    pub of: Expected,
    pub rust_sha256: String,
    pub proof: Proof,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proof {
    /// `agree`, `refused` or `off`.
    pub verdict: String,
    pub cause: Option<String>,
    pub request_sha256: String,
    pub answer_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryArgs {
    pub expected: Vec<Expected>,
    pub batches: Vec<BatchResult>,
}

/// IX counts every case; then, and only then, the worker is asked and compared byte for byte.
fn batch(args: BatchArgs, time: Duration) -> Result<BatchResult, String> {
    let of = Expected::of(args.batch, &args.cases);
    let run = RunDir::open(Path::new(&args.run_dir));
    let abandoned = || run.is_concluded();
    let (start, mut work) = (Instant::now(), 0);
    let (mut request, mut counts) = (String::new(), String::new());
    for case in &args.cases {
        let refused = |why: String| format!("case {:?}: {why}", case.id);
        if start.elapsed() > time {
            return Err(refused("too late, the batch had its time".into()));
        }
        if abandoned() {
            return Err(refused("the run was abandoned".into()));
        }
        let f = read_firings(&case.firings).map_err(refused)?;
        let (rows, columns) = (case.catalog.len(), f.exemplars.len());
        if rows > MAX_ROWS || columns > MAX_COLUMNS {
            return Err(refused(format!(
                "{rows} rows and {columns} columns, too large"
            )));
        }
        // Finding equal rows compares each with each.
        work += rows * rows * columns;
        if work > MAX_WORK {
            return Err(refused("too much work for one batch".into()));
        }
        let catalog = case.catalog.iter().map(|&id| Invariant {
            id,
            domain: String::new(),
            description: String::new(),
            artifact: String::new(),
            status: InvariantStatus::Tested,
        });
        let m = strict_matrix(catalog.collect(), f.clone())
            .map_err(|defects| refused(format!("{defects:?}")))?;
        let (rows, columns) = m.shape();
        counts += &format!(
            "{rows} {columns} {} {} {}\n",
            m.orphan_invariants().len(),
            m.coverage_gaps().len(),
            m.redundancy_pairs().len()
        );
        // Written from the firings, not from the matrix: an error of the matrix would show.
        request += &format!("summary {columns}");
        for id in &case.catalog {
            let hits = f.fired.get(id);
            request.push(' ');
            request.extend(f.exemplars.iter().map(
                |e| match hits.is_some_and(|h| h.contains(&e.id)) {
                    true => '1',
                    false => '0',
                },
            ));
        }
        request.push('\n');
    }
    let rust = format!("ix-cover-v2 OK {}\n{counts}", args.cases.len());
    let name = |what: &str| format!("batch-{}.{what}.txt", args.batch);
    run.write(&name("request"), request.as_bytes())?;
    run.write(&name("rust"), rust.as_bytes())?;

    let (verdict, cause, answer) = match &args.worker {
        None => ("off", None, None),
        Some(ask) => match launch(ask, request.as_bytes(), &abandoned) {
            Ok(a) if a == rust.as_bytes() => ("agree", None, Some(a)),
            Ok(a) => ("refused", Some("the answers differ".to_string()), Some(a)),
            Err(why) => ("refused", Some(why), None),
        },
    };
    if let Some(a) = &answer {
        run.write(&name("worker"), a)?;
    }
    Ok(BatchResult {
        of,
        rust_sha256: sha256(rust.as_bytes()),
        proof: Proof {
            verdict: verdict.into(),
            cause,
            request_sha256: sha256(request.as_bytes()),
            answer_sha256: answer.as_deref().map(sha256),
        },
    })
}

fn launch(ask: &Ask, request: &[u8], stop: &dyn Fn() -> bool) -> Result<Vec<u8>, String> {
    let limits = Limits {
        time: Duration::from_millis(ask.time_ms),
        output: 1 << 20,
        memory: 512 << 20,
    };
    Worker::load(Path::new(&ask.program), &ask.sha256)?.run(
        &["ix-cover-v2", "lot"],
        request,
        limits,
        stop,
    )
}

/// Every announced batch exactly once, for exactly the announced cases, and no other. Then `agree`
/// if all agree, `off` if none was asked, `refused` otherwise.
pub fn summary(args: SummaryArgs) -> Result<Value, String> {
    let mut left = BTreeMap::new();
    for e in &args.expected {
        if left.insert(e.batch, e).is_some() {
            return Err(format!("batch {} is announced twice", e.batch));
        }
    }
    if left.is_empty() {
        return Err("no batch is announced".into());
    }
    for b in &args.batches {
        match left.remove(&b.of.batch) {
            Some(e) if *e == b.of => {}
            Some(_) => return Err(format!("batch {} is not for its cases", b.of.batch)),
            None => {
                return Err(format!(
                    "batch {} is repeated or was not announced",
                    b.of.batch
                ))
            }
        }
    }
    if let Some(missing) = left.keys().next() {
        return Err(format!("batch {missing} is missing"));
    }
    let all = |v: &str| args.batches.iter().all(|b| b.proof.verdict == v);
    let verdict = match (all("agree"), all("off")) {
        (true, _) => "agree",
        (_, true) => "off",
        _ => "refused",
    };
    Ok(json!({
        "verdict": verdict,
        "cases": args.expected.iter().map(|e| e.cases).sum::<usize>(),
        "batches": args.batches,
    }))
}

/// Between a skill and its typed arguments. `from` references are resolved before.
fn typed<A: for<'a> Deserialize<'a>, R: Serialize>(
    slots: &[Slot],
    f: impl Fn(A) -> Result<R, String>,
) -> Result<Slot, ToolError> {
    let [Slot::Json(args)] = slots else {
        return Err(ToolError::Exec("one JSON argument is expected".into()));
    };
    serde_json::from_value(args.clone())
        .map_err(|e| e.to_string())
        .and_then(f)
        .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
        .map(Slot::Json)
        .map_err(ToolError::Exec)
}

const fn skill(name: &'static str, doc: &'static str, fn_ptr: ToolFn) -> ToolDescriptor {
    fn no_schema() -> Value {
        Value::Null
    }
    ToolDescriptor {
        name,
        domain: "experiment",
        crate_name: "ix-coverage-shadow",
        doc,
        inputs: &[],
        outputs: &[],
        governance_tags: &[],
        json_schema: no_schema,
        output_schema: no_schema,
        fn_ptr,
    }
}

#[distributed_slice(IX_TOOLS)]
#[linkme(crate = linkme)]
static BATCH: ToolDescriptor = skill(BATCH_SKILL, "Count one batch, then compare.", |s| {
    typed(s, |args| batch(args, MAX_TIME))
});

#[distributed_slice(IX_TOOLS)]
#[linkme(crate = linkme)]
static SUMMARY: ToolDescriptor = skill(SUMMARY_SKILL, "One verdict for all batches.", |s| {
    typed(s, summary)
});

#[cfg(test)]
mod tests {
    use super::*;

    fn result(batch: u32, verdict: &str) -> BatchResult {
        BatchResult {
            of: Expected::of(batch, &[]),
            rust_sha256: String::new(),
            proof: Proof {
                verdict: verdict.into(),
                cause: None,
                request_sha256: String::new(),
                answer_sha256: None,
            },
        }
    }

    fn verdict(expected: &[u32], batches: Vec<BatchResult>) -> Result<String, String> {
        let expected = expected.iter().map(|&b| Expected::of(b, &[])).collect();
        summary(SummaryArgs { expected, batches }).map(|v| v["verdict"].as_str().unwrap().into())
    }

    #[test]
    fn the_batches_are_exactly_those_announced() {
        let a = |b| result(b, "agree");
        assert_eq!(verdict(&[1, 2], vec![a(2), a(1)]), Ok("agree".into()));
        for (expected, batches, why) in [
            (vec![1, 2], vec![a(1)], "2 is missing"),
            (vec![1, 2], vec![], "1 is missing"),
            (vec![1, 2], vec![a(1), a(1)], "1 is repeated"),
            (vec![1, 2], vec![a(1), a(2), a(2)], "2 is repeated"),
            (
                vec![1],
                vec![a(1), a(2)],
                "2 is repeated or was not announced",
            ),
            (vec![1, 1], vec![a(1), a(1)], "1 is announced twice"),
            (vec![], vec![], "no batch"),
        ] {
            assert!(
                verdict(&expected, batches).unwrap_err().contains(why),
                "{why}"
            );
        }
        let case = Case {
            id: "x".into(),
            catalog: vec![],
            firings: String::new(),
        };
        let mut other = a(1);
        other.of = Expected::of(1, &[case]);
        assert!(verdict(&[1], vec![other])
            .unwrap_err()
            .contains("not for its cases"));
    }

    #[test]
    fn a_batch_stops_when_its_time_is_over_or_its_run_is() {
        let p = std::env::temp_dir().join(format!("ix-shadow-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        let run = RunDir::claim(&p, &Value::Null).unwrap();
        let case = Case {
            id: "x".into(),
            catalog: vec![],
            firings: r#"{"exemplars": [], "fired": {}}"#.into(),
        };
        let go = |batch_number, time| {
            let args = BatchArgs {
                batch: batch_number,
                run_dir: p.to_str().unwrap().into(),
                worker: None,
                cases: vec![case.clone()],
            };
            batch(args, time).map(|b| b.proof.verdict)
        };
        assert_eq!(go(1, MAX_TIME), Ok("off".into()));
        assert!(go(2, Duration::ZERO).unwrap_err().contains("too late"));
        run.abandon("enough").unwrap();
        assert!(go(3, MAX_TIME).unwrap_err().contains("abandoned"));
        assert!(!p.join("batch-2.rust.txt").exists() && !p.join("batch-3.rust.txt").exists());
        let _ = std::fs::remove_dir_all(p);
    }

    #[test]
    fn one_batch_without_proof_is_enough_to_refuse() {
        let r = |a: &str, b: &str| verdict(&[1, 2], vec![result(1, a), result(2, b)]).unwrap();
        assert_eq!(r("agree", "agree"), "agree");
        assert_eq!(r("off", "off"), "off");
        for (a, b) in [("agree", "refused"), ("off", "agree"), ("agree", "Agree")] {
            assert_eq!(r(a, b), "refused");
        }
    }
}
