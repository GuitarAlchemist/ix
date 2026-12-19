# IX Q*: returned path cost versus search optimality

Reproduced against ix-search at [IX 949f992](https://github.com/GuitarAlchemist/ix/tree/949f992de37d4a25f22a4b567e1063ede15bfe9f), compiling the real pinned astar.rs and qstar.rs directly with rustc 1.85.1. The test harness independently sums the returned edges, checks the actions, and exhaustively searches each tiny acyclic graph. Both fixtures use a consistent, admissible tabular heuristic with zero at the goal and strictly positive integer edge weights.

| Fixture | Original | Ignore stale queue entries | Also reopen on strictly lower g |
|---|---|---|---|
| Four nodes (weight 1) | Returned S→B→A→G costs 5; reported 6 | Reports 5 for the path of cost 5 | Reports 5 for the path of cost 5 |
| Five nodes (weight 1) | Reports 7 for cost-7 path; optimal cost is 6 | Still reports 7 for cost-7 path | Returns S→B→C→A→G at cost 6 |

On the four-node graph, the older queue entry for A has g=3 and priority 3; the improved entry has g=2 and priority 5. The old entry is expanded, but path reconstruction sees the newer predecessor. On the five-node graph the cheaper prefix reaches A after A was closed; a stale-entry guard alone does not reopen it. The combined scratch changes pass both new tests and all six existing Rust tests from the two compiled modules. No repo files were changed; this is not the full workspace suite or a throughput benchmark.

## Lean's boundary

QStarContract.lean proves that carrying the exact path-cost witness in each queue entry preserves equality of reported and reconstructed cost under arbitrary extensions. It also proves the conditional algebraic weighted bound: for integer weight ≥ 1, the result meets the bound if there is an optimal-prefix frontier witness with an admissible remaining estimate and the returned goal cost is at most that witness's queue priority. This does not prove that the Rust queue establishes those premises. Two concrete Lean theorems encode the measured cost disagreements. Lean checks the mathematical model over Nat; it does not verify f64, queue behavior, or the patch for all graphs. The scratch change is specific to single-head qstar_weighted; other variants, immutable path reconstruction, numeric validation, integration, and performance remain open.

## Reproduce

Run ./verify.sh with Lean 4.19.0 and rustc available (override with LEAN and RUSTC).
It fetches two source files at the exact IX pin if not provided, verifies their Git blob IDs, and runs all three Rust variants in a disposable directory. The baseline failures are expected, not skipped. No Cargo build, Mathlib, model or GPU needed. See verification.txt.
