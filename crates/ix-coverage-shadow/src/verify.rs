//! Check a concluded run again, from its raw files and its input.
//!
//! The counts are redone from the request lines by [`count`], which shares no code with the matrix of
//! IX, and the request lines from the input. A read-only `outcome.json` alone proves nothing: whoever
//! owns the directory can rewrite it. What is checked here is that it follows from the input and the
//! answers kept next to it.
//!
//! A case that a run would refuse is refused here too, by the same gate and with the same bounds, so a
//! record made by hand for such a case does not pass.
//!
//! It is still this repository that checks itself. The files are plain text so that anybody can do the
//! same with other tools.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::{json, Value};

use crate::admission::{Admission, MAX_TIME};
use crate::compare::{plan, read};
use crate::run_dir::{CLAIM, OUTCOME};
use crate::skills::{summary, BatchResult, Case, SummaryArgs, MAX_ANSWER};
use crate::worker::read_file;
use crate::{json as strict, sha256};

/// Larger than any claim or conclusion.
const MAX_RECORD: usize = 1 << 20;

/// Check the run in `out` against `input`. Gives its verdict, or the first thing that does not hold.
pub fn verify(input: &[u8], out: &Path) -> Result<Value, String> {
    let file = |name: &str, max: usize| read_file(&out.join(name), max as u64);
    let text =
        String::from_utf8(file(OUTCOME, MAX_RECORD)?).map_err(|e| format!("{OUTCOME}: {e}"))?;
    let outcome = strict::value(&text).map_err(|e| format!("{OUTCOME}: {e}"))?;
    let cases = read(input)?;
    let batches: Vec<BatchResult> = serde_json::from_value(outcome["batches"].clone())
        .map_err(|e| format!("{OUTCOME} concludes on no result: {e}"))?;

    // The same conclusion again, from the batches it names and those the input calls for.
    let expected = plan(&cases).map(|(of, _)| of).collect();
    let mut again = summary(SummaryArgs {
        expected,
        batches: batches.clone(),
    })?;
    again["authority"] = json!("rust");
    again["input_sha256"] = json!(sha256(input));
    again["worker_sha256"] = outcome["worker_sha256"].clone();
    if again != outcome {
        return Err(format!(
            "{OUTCOME} does not follow from its batches and this input"
        ));
    }
    // What was written before anything ran says the same.
    let claim = String::from_utf8(file(CLAIM, MAX_RECORD)?).map_err(|e| format!("{CLAIM}: {e}"))?;
    let named = ["authority", "input_sha256", "worker_sha256"];
    let named: BTreeMap<_, _> = named.map(|k| (k, &outcome[k])).into();
    if strict::value(&claim) != Ok(json!(named)) {
        return Err(format!("{CLAIM} is not for this run"));
    }
    let asked = !outcome["worker_sha256"].is_null();

    let mut names = BTreeSet::from([CLAIM.to_string(), OUTCOME.to_string()]);
    for (of, cases) in plan(&cases) {
        let wrong = |what: &str| format!("batch {}: {what}", of.batch);
        // `summary` has just checked that there is exactly one.
        let result = batches.iter().find(|b| b.of == of).ok_or("no such batch")?;
        let proof = &result.proof;
        let mut kept = |what: &str, max: usize| {
            let name = format!("batch-{}.{what}.txt", of.batch);
            let bytes = file(&name, max);
            names.insert(name);
            bytes
        };
        let mut request = String::new();
        let mut counts = format!("ix-cover-v2 OK {}\n", cases.len());
        let mut gate = Admission::new(MAX_TIME, &|| false);
        for case in cases {
            gate.admit(case)?;
            let line = line(case).ok_or_else(|| wrong("a case is not readable"))?;
            counts += &count(&line);
            request += &line;
            request.push('\n');
        }
        if kept("request", request.len())? != request.as_bytes()
            || sha256(request.as_bytes()) != proof.request_sha256
        {
            return Err(wrong("the request is not the one its cases give"));
        }
        if kept("rust", counts.len())? != counts.as_bytes()
            || sha256(counts.as_bytes()) != result.rust_sha256
        {
            return Err(wrong("the counts of IX are not those of the request"));
        }
        let answer = match &proof.answer_sha256 {
            None => None,
            Some(hash) => Some(kept("worker", MAX_ANSWER)?).filter(|a| sha256(a) == *hash),
        };
        let holds = match (proof.verdict.as_str(), &proof.cause, answer) {
            ("off", None, None) => !asked && proof.answer_sha256.is_none(),
            ("agree", None, Some(a)) => {
                is_hash(&outcome["worker_sha256"]) && a == counts.as_bytes()
            }
            ("refused", Some(_), Some(a)) => asked && a != counts.as_bytes(),
            ("refused", Some(_), None) => asked && proof.answer_sha256.is_none(),
            _ => false,
        };
        if !holds {
            return Err(wrong("the verdict does not follow from the answer kept"));
        }
    }
    for entry in std::fs::read_dir(out).map_err(|e| e.to_string())? {
        let name = entry.map_err(|e| e.to_string())?.file_name();
        let name = name.to_string_lossy();
        if !names.contains(&*name) {
            return Err(format!("{name} is not part of the run"));
        }
    }
    Ok(json!({"verified": true, "verdict": outcome["verdict"], "cases": cases.len()}))
}

fn is_hash(v: &Value) -> bool {
    let hex = |c: u8| c.is_ascii_digit() || (b'a'..=b'f').contains(&c);
    v.as_str()
        .is_some_and(|s| s.len() == 64 && s.bytes().all(hex))
}

/// The request line of a case, straight from its text.
fn line(case: &Case) -> Option<String> {
    let firings = strict::value(&case.firings).ok()?;
    let exemplars = firings["exemplars"].as_array()?;
    let mut line = format!("summary {}", exemplars.len());
    for id in &case.catalog {
        let none = vec![];
        let hits = match &firings["fired"][id.to_string()] {
            Value::Null => &none,
            hits => hits.as_array()?,
        };
        line.push(' ');
        line.extend(exemplars.iter().map(|e| match hits.contains(&e["id"]) {
            true => '1',
            false => '0',
        }));
    }
    Some(line)
}

/// Rows, columns, empty rows, columns without a one, and pairs of equal rows that are not empty.
fn count(line: &str) -> String {
    let rows: Vec<&[u8]> = line.split(' ').skip(2).map(str::as_bytes).collect();
    let columns = line
        .split(' ')
        .nth(1)
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    let empty = |r: &&&[u8]| !r.contains(&b'1');
    let orphans = rows.iter().filter(empty).count();
    let gaps = (0..columns)
        .filter(|&c| rows.iter().all(|r| r[c] == b'0'))
        .count();
    let mut full: Vec<_> = rows.iter().filter(|r| !empty(r)).collect();
    full.sort();
    let groups = full.chunk_by(|a, b| a == b).map(<[_]>::len);
    let pairs: usize = groups.map(|n| n * (n - 1) / 2).sum();
    format!("{} {columns} {orphans} {gaps} {pairs}\n", rows.len())
}
