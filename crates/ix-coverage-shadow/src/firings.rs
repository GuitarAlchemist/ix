//! Strict entry to the coverage matrix, for callers that need proof that no datum was dropped.
//!
//! [`CoverageMatrix::new`] is tolerant by design and stays so: a hit on an exemplar that was never
//! declared, or an invariant absent from the catalog, is ignored. That suits a report. It does not
//! suit a proof, because the matrix then answers for less data than it was given. This module adds
//! a check in front of the constructor and changes nothing in it: whatever it accepts gives exactly
//! the matrix `CoverageMatrix::new` gives.
//!
//! [`matrix_from_text`] is the way in. A typed [`Firings`] has already lost what reading merges: a
//! repeated key, or an exemplar listed twice for one invariant. The text still shows them.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use ix_invariant_coverage::coverage::{CoverageMatrix, Exemplar, Firings};
use ix_invariant_coverage::invariant::Invariant;

/// A reason why the matrix would not carry the whole input.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Defect {
    /// `fired` names an exemplar that `exemplars` does not declare: the hit would be dropped.
    UnknownExemplar { invariant: u32, exemplar: String },
    /// `fired` names an invariant that the catalog does not hold: its hits would be dropped.
    UnknownInvariant { invariant: u32 },
    /// Declared twice: hits go to the last column, the others look like coverage gaps.
    DuplicateExemplar { exemplar: String },
    /// Listed twice: two identical rows, reported as redundant with itself.
    DuplicateInvariant { invariant: u32 },
}

/// Every defect, sorted, each reported once. Empty when the matrix carries the whole input.
pub fn defects(invariants: &[Invariant], firings: &Firings) -> Vec<Defect> {
    let mut found = BTreeSet::new();
    let mut exemplars = BTreeSet::new();
    for e in &firings.exemplars {
        if !exemplars.insert(e.id.as_str()) {
            found.insert(Defect::DuplicateExemplar {
                exemplar: e.id.clone(),
            });
        }
    }
    let mut ids = BTreeSet::new();
    for i in invariants {
        if !ids.insert(i.id) {
            found.insert(Defect::DuplicateInvariant { invariant: i.id });
        }
    }
    for (&invariant, hits) in &firings.fired {
        if !ids.contains(&invariant) {
            found.insert(Defect::UnknownInvariant { invariant });
        }
        for hit in hits.iter().filter(|h| !exemplars.contains(h.as_str())) {
            found.insert(Defect::UnknownExemplar {
                invariant,
                exemplar: hit.clone(),
            });
        }
    }
    found.into_iter().collect()
}

/// [`CoverageMatrix::new`], or every reason why it would lose data.
pub fn strict_matrix(
    invariants: Vec<Invariant>,
    firings: Firings,
) -> Result<CoverageMatrix, Vec<Defect>> {
    let found = defects(&invariants, &firings);
    if found.is_empty() {
        Ok(CoverageMatrix::new(invariants, firings))
    } else {
        Err(found)
    }
}

/// Why a text gives no matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The text itself: not JSON, a repeated key, an unknown field, a repeated hit.
    Text(String),
    /// The text is sound, but the matrix would not carry all of it.
    Defects(Vec<Defect>),
}

/// The fields that [`ix_invariant_coverage::coverage::FiringsEnvelope`] adds around the firings.
const ENVELOPE: [&str; 7] = [
    "domain",
    "emitted_at",
    "metric_name",
    "metric_value",
    "oracle_status",
    "summary",
    "problems",
];

#[derive(Deserialize)]
struct RawFirings {
    exemplars: Vec<RawExemplar>,
    fired: BTreeMap<String, Vec<String>>,
    #[serde(flatten)]
    others: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawExemplar {
    id: String,
    description: String,
    kind: String,
}

/// Read firings, bare or in their envelope, without merging or dropping anything.
pub fn read_firings(text: &str) -> Result<Firings, String> {
    let raw: RawFirings = crate::json::from_str(text)?;
    if let Some(k) = raw.others.keys().find(|k| !ENVELOPE.contains(&k.as_str())) {
        return Err(format!("unknown field {k:?}"));
    }
    let mut fired = BTreeMap::new();
    for (key, hits) in raw.fired {
        let invariant: u32 = key.parse().map_err(|_| format!("invariant id {key:?}"))?;
        if invariant.to_string() != key {
            return Err(format!("invariant id {key:?} is not canonical"));
        }
        let mut set = BTreeSet::new();
        for hit in hits {
            if !set.insert(hit.clone()) {
                return Err(format!("invariant {invariant} lists {hit:?} twice"));
            }
        }
        fired.insert(invariant, set);
    }
    let exemplars = raw.exemplars.into_iter().map(|e| Exemplar {
        id: e.id,
        description: e.description,
        kind: e.kind,
    });
    Ok(Firings {
        exemplars: exemplars.collect(),
        fired,
    })
}

/// The matrix of a firings text, or every reason why it would lose data.
pub fn matrix_from_text(invariants: Vec<Invariant>, text: &str) -> Result<CoverageMatrix, Refusal> {
    let firings = read_firings(text).map_err(Refusal::Text)?;
    strict_matrix(invariants, firings).map_err(Refusal::Defects)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ix_invariant_coverage::coverage::FiringsEnvelope;
    use ix_invariant_coverage::invariant::InvariantStatus;

    fn catalog(ids: &[u32]) -> Vec<Invariant> {
        ids.iter()
            .map(|&id| Invariant {
                id,
                domain: String::new(),
                description: String::new(),
                artifact: String::new(),
                status: InvariantStatus::Tested,
            })
            .collect()
    }

    fn text(fired: &str) -> String {
        let e = |i: &str| format!(r#"{{"id":"{i}","description":"","kind":""}}"#);
        format!(r#"{{"exemplars":[{},{}],"fired":{fired}}}"#, e("a"), e("b"))
    }

    #[test]
    fn what_it_accepts_gives_the_public_matrix() {
        let t = text(r#"{"1":["a"],"2":["b","a"],"3":[]}"#);
        let public: Firings = serde_json::from_str(&t).unwrap();
        let envelope = FiringsEnvelope::wrap(public.clone(), "now".into());
        let enveloped = serde_json::to_string(&envelope).unwrap();
        let public = CoverageMatrix::new(catalog(&[1, 2, 3]), public);
        for t in [t, enveloped] {
            let strict = matrix_from_text(catalog(&[1, 2, 3]), &t).ok().unwrap();
            assert_eq!(strict.shape(), public.shape());
            assert_eq!(strict.rank(), public.rank());
            assert_eq!(strict.redundancy_pairs(), public.redundancy_pairs());
            assert_eq!(strict.coverage_gaps(), public.coverage_gaps());
        }
    }

    #[test]
    fn what_the_public_reading_merges_or_drops_is_refused() {
        let unknown = |invariant, e: &str| Defect::UnknownExemplar {
            invariant,
            exemplar: e.into(),
        };
        let refused = |ids: &[u32], t: &str| matrix_from_text(catalog(ids), t).err().unwrap();
        for (fired, why) in [
            (r#"{"1":["a"],"1":["b"]}"#, "repeated"),
            (r#"{"1":["a"],"\u0031":["b"]}"#, "repeated"),
            (r#"{"1":["a","a"]}"#, "twice"),
            (r#"{"01":["a"]}"#, "canonical"),
            (r#"{"+1":["a"]}"#, "canonical"),
            (r#"{"x":["a"]}"#, "invariant id"),
        ] {
            let Refusal::Text(m) = refused(&[1], &text(fired)) else {
                panic!("{fired}")
            };
            assert!(m.contains(why), "{fired}: {m}");
        }
        let extra = text("{}").replacen('{', r#"{"note":1,"#, 1);
        assert!(matches!(refused(&[1], &extra), Refusal::Text(m) if m.contains("note")));
        assert_eq!(
            refused(&[1, 1], &text(r#"{"1":["z"],"9":["a"]}"#)),
            Refusal::Defects(vec![
                unknown(1, "z"),
                Defect::UnknownInvariant { invariant: 9 },
                Defect::DuplicateInvariant { invariant: 1 },
            ])
        );
        let twice = text("{}").replace(r#""id":"b""#, r#""id":"a""#);
        let d = Defect::DuplicateExemplar {
            exemplar: "a".into(),
        };
        assert_eq!(refused(&[1], &twice), Refusal::Defects(vec![d]));
    }
}
