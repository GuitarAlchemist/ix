//! `.cp` files written by the two editors' own exporters (see `tests/fixtures/NOTICE.md`): ORIPA
//! 1.81 and Oriedita 1.1.3, each converting the same two IX-made FOLD patterns.
//!
//! `common` is one of each line type, so it pins the code table: both editors must read to the
//! pattern the FOLD file states. `flat` adds one explicit `F` segment, and the editors disagree
//! on it: ORIPA drops it from the file, Oriedita writes it with code 4. The reader treats 4 as an
//! auxiliary line, so no mapping of `F` is assumed here; the divergence is pinned as it is, and
//! whether `.cp` should carry `F` stays open (issue #566).

use ix_origami::cp::read_cp;
use ix_origami::local::local_theorems;
use ix_origami::Fold;
use sha2::{Digest, Sha256};

const TOL: f64 = 1e-6;

const ORIPA_COMMON: &[u8] = include_bytes!("fixtures/oripa-common.cp");
const ORIEDITA_COMMON: &[u8] = include_bytes!("fixtures/oriedita-common.cp");
const ORIPA_FLAT: &[u8] = include_bytes!("fixtures/oripa-flat.cp");
const ORIEDITA_FLAT: &[u8] = include_bytes!("fixtures/oriedita-flat.cp");
const COMMON_FOLD: &str = include_str!("fixtures/common.fold");
const FLAT_FOLD: &str = include_str!("fixtures/flat.fold");

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn read(bytes: &[u8]) -> ix_origami::cp::CpRead {
    read_cp(std::str::from_utf8(bytes).unwrap(), TOL).unwrap()
}

/// The pattern as a sorted list of `assignment x1 y1 x2 y2`, ends ordered: independent of the
/// order of the lines and of the vertex numbering.
fn normalized(f: &Fold) -> Vec<String> {
    let a: Vec<String> = f
        .edges_assignment
        .iter()
        .map(|a| format!("{a:?}"))
        .collect();
    lines(&f.vertices_coords, &f.edges_vertices, &a)
}

fn lines(xy: &[[f64; 2]], edges: &[[usize; 2]], assignment: &[String]) -> Vec<String> {
    let mut v: Vec<String> = edges
        .iter()
        .zip(assignment)
        .map(|(e, a)| {
            let (p, q) = (xy[e[0]], xy[e[1]]);
            let (p, q) = if p <= q { (p, q) } else { (q, p) };
            format!("{a} {} {} {} {}", p[0], p[1], q[0], q[1])
        })
        .collect();
    v.sort();
    v
}

/// The IX-made FOLD fixtures hold a crease pattern only, with no `faces_vertices`, which
/// `Fold` requires; the three arrays the comparison needs are read from the JSON directly.
fn from_fold_file(text: &str) -> Vec<String> {
    let v: serde_json::Value = serde_json::from_str(text).unwrap();
    let xy: Vec<[f64; 2]> = serde_json::from_value(v["vertices_coords"].clone()).unwrap();
    let edges: Vec<[usize; 2]> = serde_json::from_value(v["edges_vertices"].clone()).unwrap();
    let a: Vec<String> = serde_json::from_value(v["edges_assignment"].clone()).unwrap();
    lines(&xy, &edges, &a)
}

#[test]
fn the_fixtures_are_the_pinned_bytes() {
    for (bytes, sha) in [
        (
            ORIPA_COMMON,
            "8eb4fd9a5a270c637b5c060377ff87c785916255e62434ad4c889bd211f80892",
        ),
        (
            ORIEDITA_COMMON,
            "75f8b5a7c38585e8e32f3cce252d10aef1ed33a20aeb265f1e1c2a3f37eb3144",
        ),
        (
            ORIPA_FLAT,
            "622bf222eaf584ab980bf0de3913bce4ebcd88874b3b60af3bc3540fc03e67fb",
        ),
        (
            ORIEDITA_FLAT,
            "7b1a67d77416030e07bc49e9afd8c57ec790959425d6565b87c2bb5706dc7165",
        ),
    ] {
        assert_eq!(sha256(bytes), sha);
    }
}

#[test]
fn both_editors_read_to_the_pattern_the_fold_file_states() {
    let want = from_fold_file(COMMON_FOLD);
    assert_eq!(want.iter().filter(|s| s.starts_with("B ")).count(), 8);
    assert_eq!(want.iter().filter(|s| s.starts_with("M ")).count(), 3);
    assert_eq!(want.iter().filter(|s| s.starts_with("V ")).count(), 1);
    for (name, bytes) in [("oripa", ORIPA_COMMON), ("oriedita", ORIEDITA_COMMON)] {
        let r = read(bytes);
        assert_eq!(r.skipped_aux, 0, "{name}");
        assert_eq!(normalized(&r.fold), want, "{name}");
        assert!(r.fold.validate().is_empty(), "{name}");
    }
}

#[test]
fn the_crease_pattern_checks_pass_on_both_and_the_folded_state_checks_refuse() {
    for (name, bytes) in [("oripa", ORIPA_COMMON), ("oriedita", ORIEDITA_COMMON)] {
        let r = read(bytes);
        let t = local_theorems(&r.fold, 1e-9);
        assert_eq!(t.applicable, 1, "{name}");
        assert!(t.kawasaki_failing.is_empty(), "{name}");
        assert!(t.maekawa_failing.is_empty(), "{name}");
        let problems = r.fold.structure();
        assert!(
            problems.iter().any(|p| p.contains("folded frame")),
            "{name}: {problems:?}"
        );
    }
}

#[test]
fn the_editors_diverge_on_the_flat_segment_and_the_reader_assumes_no_mapping() {
    let common = from_fold_file(COMMON_FOLD);
    let flat = from_fold_file(FLAT_FOLD);
    // The FOLD file is the common pattern plus one F segment.
    assert_eq!(flat.len(), common.len() + 1);
    assert_eq!(flat.iter().filter(|s| s.starts_with("F ")).count(), 1);

    // ORIPA leaves the F segment out of the file: nothing to skip, the common pattern results.
    let oripa = read(ORIPA_FLAT);
    assert_eq!(oripa.skipped_aux, 0);
    assert_eq!(normalized(&oripa.fold), common);

    // Oriedita writes it as code 4, a code both editors' readers load as an auxiliary line.
    // 4 is therefore not a shared F contract: it is counted, left out, and not read as F.
    let oriedita = read(ORIEDITA_FLAT);
    assert_eq!(oriedita.skipped_aux, 1);
    assert_eq!(normalized(&oriedita.fold), common);
    assert!(ORIEDITA_FLAT.ends_with(b"4 -150.0 -150.0 -130.0 -130.0\n"));
}
