//! One run: read the cases, plan the batches, go through the pipeline of IX, conclude.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use ix_pipeline::executor::{execute, NoCache};
use ix_pipeline::lower::lower;
use ix_pipeline::spec::{PipelineSpec, StageSpec};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::run_dir::RunDir;
use crate::skills::{Ask, BatchArgs, Case, Expected, BATCH_SKILL, SUMMARY_SKILL};
use crate::worker::none_left;
use crate::{json as strict, sha256};

/// Cases in one launch: starting the program costs far more than answering one case.
const BATCH: usize = 4096;
/// Bounds of one run. With those of a batch, they bound the whole of it.
pub const MAX_INPUT: u64 = 16 << 20;
const MAX_CASES: usize = 16 * BATCH;
const MAX_WORKER_MS: u64 = 60_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    cases: Vec<Case>,
}

/// The cases of an input, read strictly.
pub fn read(input: &[u8]) -> Result<Vec<Case>, String> {
    if input.len() as u64 > MAX_INPUT {
        return Err("input: too large".into());
    }
    let text = std::str::from_utf8(input).map_err(|e| format!("input: {e}"))?;
    let Input { cases } = strict::from_str(text).map_err(|e| format!("input: {e}"))?;
    if cases.is_empty() || cases.len() > MAX_CASES {
        return Err(format!(
            "input: {} cases, not 1 to {MAX_CASES}",
            cases.len()
        ));
    }
    let mut ids = BTreeSet::new();
    match cases.iter().find(|c| !ids.insert(&c.id)) {
        Some(twice) => Err(format!("input: case {:?} appears twice", twice.id)),
        None => Ok(cases),
    }
}

/// How the cases are split, decided before anything runs.
pub fn plan(cases: &[Case]) -> impl Iterator<Item = (Expected, &[Case])> {
    let batches = (1u32..).zip(cases.chunks(BATCH));
    batches.map(|(batch, cases)| (Expected::of(batch, cases), cases))
}

/// Compare the cases of `input` in the new directory `out`. Without `worker`, nothing is launched
/// and the verdict is `off`.
///
/// An error means that there is no result. It is written down as well, once the run is claimed.
pub fn compare(input: &[u8], out: &Path, worker: Option<Ask>) -> Result<Value, String> {
    let cases = read(input)?;
    if worker.as_ref().is_some_and(|w| w.time_ms > MAX_WORKER_MS) {
        return Err(format!("a worker has {MAX_WORKER_MS} ms at most"));
    }
    let mut outcome = json!({
        "authority": "rust",
        "input_sha256": sha256(input),
        "worker_sha256": worker.as_ref().map(|w| &w.sha256),
    });
    let run = RunDir::claim(out, &outcome)?;
    let done = pipeline(&run, cases, worker);
    let more = match &done {
        Ok(summary) => summary.clone(),
        Err(why) => json!({"verdict": "no result", "cause": why}),
    };
    for (key, value) in more.as_object().into_iter().flatten() {
        outcome[key] = value.clone();
    }
    // One of two wins here, this conclusion or `abandon`.
    if let Err(why) = run.conclude(&outcome) {
        if run.is_abandoned() && none_left() {
            run.confirm_stopped()?;
        }
        return Err(why);
    }
    done.map(|_| outcome)
}

fn pipeline(run: &RunDir, cases: Vec<Case>, worker: Option<Ask>) -> Result<Value, String> {
    let run_dir = run.path().to_str().ok_or("the directory is not UTF-8")?;
    let mut spec = PipelineSpec {
        version: "1".into(),
        params: Default::default(),
        stages: Default::default(),
        x_editor: Value::Null,
    };
    let mut stage = |name: String, skill: &str, args: Value| {
        let stage = StageSpec {
            skill: skill.into(),
            args,
            deps: vec![],
            cache: Some(false),
        };
        spec.stages.insert(name, stage);
    };
    let (mut expected, mut from) = (vec![], vec![]);
    for (of, cases) in plan(&cases) {
        let batch = of.batch;
        let name = format!("batch-{batch}");
        expected.push(of);
        from.push(json!({ "from": name }));
        let args = BatchArgs {
            batch,
            run_dir: run_dir.into(),
            worker: worker.clone(),
            cases: cases.to_vec(),
        };
        stage(name, BATCH_SKILL, json!(args));
    }
    let args = json!({"expected": expected, "batches": from});
    stage("summary".into(), SUMMARY_SKILL, args);

    let dag = lower(&spec).map_err(|e| e.to_string())?;
    let done = execute(&dag, &HashMap::new(), &NoCache).map_err(|e| e.to_string())?;
    if done.cache_hits != 0 {
        return Err("a stage was not computed".into());
    }
    let summary = done.output("summary").ok_or("no summary")?;
    Ok(summary.clone())
}
