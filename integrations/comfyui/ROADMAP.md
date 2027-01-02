# IX–ComfyUI roadmap

**Scope:** experimental interoperability and evidence-driven engineering. No automatic promotion. Milestones are acceptance gates, not dates or promises of production readiness.

| Milestone | Capability | Qualification / exit criterion | State |
|---|---|---|---|
| R01 | Two directional adapters, fixed IXPipeline node, recorded witness verification | Native Rust + pinned MCP; deterministic synthetic fixtures and rejection tests; public-safe source | Prototype qualified; integration review |
| R02 | Real CPU round trip through a pinned ComfyUI server | One accepted prompt; controlled client interruption; GET-only reconciliation; exact graph/client/result binding; no duplicate effect | Experiment qualified for fixed contract only; public source retains read-only verification, not live dispatch |
| R03 | Typed ComfyUI graph import and comparison projection | Source/catalog hashes; DAG validation; partial types preserved; costs explicitly unmeasured when absent | Importer/bench prototype; visual integration review separate |
| R04 | Common graph IR, preparation gate and proposal evaluator | Native IX YAML, API JSON, known/unknown types and effects; resource policy and no-grant preparation; comparable evidence; HOLD on missing information | Prototype ready for source and CI review |
| R05 | Production-shaped experimental backend registry | Register versioned backend and capabilities with existing IX pipeline/effect catalog; prove permission boundary, preparation-only default, disabled live dispatch | Open |
| R06 | Durable effect admission and recovery | Atomic pre-POST intent, bound single-use authorization, host snapshot freshness, crash/lost-response/concurrent-caller tests and reconciliation on real CPU fixture | Open |
| R07 | Atlas evidence navigation and optional estimate/calibration | Read-only import and verified receipt panels; graph and costs, source references, unknown markers; browser and interaction QA on supported platforms | Open; separate Code Atlas change |
| R08 | Reproducible generative experiment loop | Controlled A/B using exact workflow/model/seed and allowed patch, real metrics and independent visual quality evaluation; no GPU job until separately authorized and resources admitted | Open |
| R09 | Wider adapters and reusable methodology | Evaluate typed integration for Blender, robotics simulation, Planetary or other tools on independent bounded experiments. Include language-specific tools, tests, metamorphic/contract checks, and agent proposals with reproducible evidence | Research backlog |

## Immediate integration checklist

1. Reuse existing IX module boundaries and ADRs; keep additions explicitly experimental and unavailable as unrestricted effects.
2. Publish only public-safe source, synthetic fixtures, contracts and reproducible CI. Keep private receipts, raw video, local configuration and model weights outside Git.
3. Execute the targeted Rust and existing ComfyUI pack regressions, lint and test fixture-based negative cases; run full repository CI as required. Document platform and toolchain limitations transparently.
4. Independent review of provenance, input bounds, cache semantics, effect authority, recovery and path/key handling. Fix or defer failures; no automatic stable activation or bypass of branch protection.
5. Link each accepted result to a testable claim and known limit. Merge experimental code only when review and required CI pass; keep runtime effects disabled unless a separate approved experiment qualifies them.

## Future work and criteria

- **Registry:** avoid duplicate tool schemas; expose catalog derivation, validate optional and conditional node inputs, identify graph format explicitly. Track compatibility separately for every supported version.
- **Budget/observability:** allow actual per-node measurements and source attribution, not guessed costs; use resource floors, explicit limits and measurable run receipts; correlate events without exposing raw secrets or private user inputs.
- **Replay:** make recovery robust under worker termination, version changes, ambiguous acknowledgments, stale claims, concurrent admissions and restart. Establish local at-most-once before considering distributed effects. Test kill/recovery and idempotent evidence publication distinctly.
- **Actionability:** use a propose → validate → authorize → execute → verify → compare → review loop. Record rejected variants with evidence; only reviewable improvements may be composed. No result may skip its independent gates.
- **Performance/quality:** benchmark with held-out seeds and workloads, matched model/configuration, actual wall-clock/VRAM/RAM/SSD counters, independent visual or domain quality assessment, and no generic superiority claim from one run.

## Stop conditions

Any unknown effect, invalid permission, unverified model/source, missing cost metric needed for an acceptance decision, stale observation, unsupported platform, partial result, conflicting evidence or regression leaves the relevant experiment on HOLD. No new GPU task, remote write or stable promotion is inferred from an earlier result. A small reproducible slice is preferable to an opaque all-purpose bridge.
