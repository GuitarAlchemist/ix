# CONTEXT — ix domain glossary

> The shared language of this repo. `/grill-with-docs` grows this file lazily as
> terms get resolved during planning; `/improve-codebase-architecture`,
> `/diagnose`, and `/tdd` read it so their output uses **our** words, not synonyms.
> This is a **seed** — add terms when a real ambiguity is resolved, not speculatively.

## What ix is

A Rust workspace (77 crates) implementing foundational **ML/math algorithms** and
**AI governance** as composable crates, exposed via an MCP server (`ix-agent`) and
CLI (`ix-cli`). Part of the GuitarAlchemist ecosystem (**ix** + **tars** + **ga**
+ **Demerzel**). Source-of-truth for cross-repo collaboration is JSON-on-disk
contracts (see `docs/contracts/`), not runtime coupling.

## Core terms

- **Crate** — a unit of capability (`ix-<domain>`). Each defines traits
  (`Regressor`, `Classifier`, `Clusterer`, `Optimizer`, …) and uses the builder
  pattern + seeded RNG for reproducibility. CPU = `f64` + `ndarray`; GPU = `f32`
  via WGPU shaders. See `README.md` for the full crate map.
- **Skill** — a capability exposed to Claude Code / agents (a `.claude/skills/<name>/SKILL.md`, or a
  plugin's `skills/<name>/SKILL.md`, invoked as `<plugin>:<name>`).
  Distinct from a **crate** (Rust library) and a **tool** (MCP-callable function).
- **Tool** — an MCP-callable function (registered in `ix-agent`; the count is
  asserted by `crates/ix-agent/tests/parity.rs` — every tool-adding PR bumps it).
  The code says tool too (`#[ix_tool]`, `ix-tool-macros`, the `registry_tools`
  list of `state/registry/tools.snapshot.json`; ix#474). In prose, docs and
  conversation say **tool** (FR: *outil IX*), never *skill*, which is the Claude
  Code term above. Until their deprecation window (ix#479), the surfaces a file
  or a script outside the repo can depend on still say skill: the `skill:` key
  of `ix.yaml` / `ix.lock`, `ix list skills` and `ix describe skill`.
- **Governance / Demerzel constitution** — all agent actions are subject to the
  Demerzel constitution (`governance/demerzel`). The **Galactic Protocol** is the
  cross-repo contract layer; **Prime Radiant** is the 3D governance-graph viz.
- **Hexavalent logic** — truth values are **T / P / U / D / F / C** (not just
  true/false/unknown/contradictory; `D` is **Doubtful** — evidence *leans false*,
  the symmetric mirror of `P` Probable — never "Disputed"). Used in `@ai:`
  annotations and belief state. The **canonical deep type** is
  `ix_types::Hexavalent`: it owns the *one* truth-table algebra
  (`and`/`or`/`not`/`implies`/`xor`/`equiv`, with `or` De Morgan-derived from
  `and` so the two can't drift) plus `polarity`/`conflicts`/`weighted`. The two
  wire-contract enums — `ix_ai_annotations::TruthValue` (the `T/P/U/D/F/C`
  annotation-schema form) and `ix_governance::TruthValue` (the governance/MCP
  `"True"`-named form) — are **adapters** that delegate their algebra to it; they
  exist only because their serialized wire formats genuinely differ.
- **`@ai:` annotation** — an inline claim marker (`@ai:invariant`/`assumption`/…)
  with a truth_value + certainty, where **`certainty := strength of live binding`**
  (test-bound → `T:test`; human-only → cap at `P:assumed`). Drift-gated in CI.
- **Federation / registrar** — the JSON-on-disk pattern where each repo declares a
  per-repo source (frontmatter / manifest) that an ix generator federates into a
  `state/<x>/catalog.jsonl`, DuckDB-queryable + drift-gated. Instances: **Streeling**
  (learnings), and the in-flight **business-value scorecard**.
- **OPTIC-K** — the mmap voicing index schema (`ix-voicings`/`ix-optick`) consumed
  by `ga`. **Voicing** = a fingered chord shape (music-domain, lives in `ga`).
- **Analyst's bench** — the in-process, in-memory DuckDB layer (`ix-duck`) over the
  JSONL/Parquet IX and `ga` already emit. Not a production engine, not a source of
  truth (see `docs/DUCKDB.md`).
- **Coordination shape** — a content-addressed, read-only advisory artifact derived
  from typed event-graph windows: balance residuals, queue pressure, tail latency,
  graph gradients or Laplacian energy, and cycle exposure. It is not a continuum
  stress tensor, routing decision, authority grant, safety verdict, or control
  command. Current execution belongs to DuckDB and IX modules; IXQL may describe or
  verify the plan but does not execute it.
- **Lens** — a read-only analyst module on the bench (`ix_duck::{chatbot, routing,
  loops, ood, maintain}`) that turns a GA artifact set into a queryable signal. A lens
  owns *analytics*, not ingest.
- **Topological fingerprint** — the *static* per-instrument Betti numbers (β₀ = connected
  components, β₁ = loops) of an embedding sample at a fixed filtration radius, computed daily
  by `ix-embedding-diagnostics` (via `ix_topo::pointcloud::betti_at_radius`) and retained in
  `state/quality-snapshots/embeddings/*.json`. Answers *"what shape does the embedding space
  have today?"* — one snapshot, no time axis.
- **Topological drift** — the *change* in an embedding space's shape between two points in time,
  measured as the `bottleneck_distance` / `wasserstein_distance` between their persistence
  diagrams (both in `ix-topo`, neither yet called by the diagnostic). Distinct from a
  **topological fingerprint** (static) and from **distributional drift** (the OOD lens /
  `ix_two_sample`, which sees a moment/quantile shift but not a shape change — a hole closing or
  clusters merging). An unproven signal: whether β₀-drift carries information the existing
  `leak_detection` metric misses is a measure-first question against the retained β₀ history.
- **Pipeline mesh** (`ix_duck::mesh`) — composing **N IX "pipelines"** (each a named
  SQL view/macro over a stream, built from IX UDFs) and correlating their outputs N×N
  to find which streams move together (clusters) and which one leads (centrality). The
  canonical shape is `condition → ix_pearson → ix_connected_components → ix_centrality`.
  DuckDB SQL is the composition language, **not** IXQL (whose executor runs governance
  pipelines, not analytics, and stays complementary — see
  `docs/adr/0004-duckdb-sql-pipeline-mesh.md` + ADR-0001). Advisory
  analysis only; betweenness/degree (not eigenvector) is the hub lens on bipartite meshes.
- **Artifact source** (`ix_duck::source`) — the deep module a **lens** reads through:
  given a file selector + a flat **column spec**, it materializes a GA-emitted JSON
  artifact set into a bench table, owning file selection, the `read_json_auto` flags,
  the empty-fallback (typed schema, 0 rows), and the **safe projection**
  (`json_extract(to_json(obj),'$.f')` / `TRY_CAST`, never struct-field access, never
  `coalesce(...,0)`). The seam that makes the absence-as-zero / struct-bind-crash
  defect class non-recurring (see `docs/solutions/.../2026-06-19-duckdb-absence-as-zero-and-struct-bind-crash.md`).
- **Activation coverage** (`activations_coverage` in `optick-sae-artifact.json`) — the
  declared share of the OPTIC-K corpus present in `feature_activations.parquet`. The
  parquet holds the **train split only** (measured 2026-09-07: 297,395 of 313,047
  voicings, **95.0%**), each row keyed by `optick_row` — its position in the *full*
  index, not in the split. So a full-corpus join legitimately misses 15,652 rows, and
  before this block existed it missed them **silently**: no error, no field, and a
  plausible-looking row count (ix#248). Coverage is *declared* (producer-side counts),
  *validated* (`validate_coverage` — additivity, staleness, a 90% floor) and
  *reconciled* (`optick_coverage.reconcile` — the declaration against the parquet's
  actual key column). Only the third layer can see the bytes; the first two compare the
  producer's numbers to themselves. Contract:
  `docs/contracts/2026-09-07-optick-sae-activations-coverage.contract.md`.
- **Capability (IXQL)** (`ix_ixql::capability`) — an adapter registered under the name
  a pipeline calls a peer operation by (`tars.research`, `alert`) or a named governance
  check by (`→ explanation_requirement`). The evaluator dispatches to it instead of
  matching on peer names, and never decides what a check *means* — that is Demerzel's.
  An unregistered name fails the run; the language's own built-ins (`ix.io.write`, …)
  cannot be registered over, so no adapter can route around the schema gate. Distinct
  from a **tool** (MCP-callable) and a **skill**: a capability is how one IXQL run
  reaches either, or something else entirely.
- **BAML step (IXQL)** (`ix_baml::BamlOperation`, dispatched by `ix_ixql::eval` for
  `→ baml.<Function>()`) — the LLM call of an IXQL run, through a function registered in
  the run's `BamlRegistry`. The registry starts empty: an unregistered function fails the
  run rather than evaluating to null. Its errors are `UnknownFunction`, `InputShape` and
  `Invocation`; it has no timeout or abstention outcome of its own. The `baml.` namespace
  is the registry's: no **capability** can be registered under it.
- **Verdict gate** — consecutive `→ when T >= 0.8: …` / `→ when C: …` steps, read as
  **one** match over the verdict (hexavalent truth + confidence) the previous
  capability attached — not as successive filters. The verdict travels *beside* the
  JSON value, never inside it. Semantics are provisional until Demerzel's spec states
  them: no verdict is an error, no matching arm stops the pipeline and is recorded in
  `RunOutcome::gates`, an unhandled `C` fails the run.
- **Loop** (`ix-loop`) — a Lua chunk run in a fresh sandbox, reaching the world only through
  the capabilities the host gives it (`claude`, `run`, `tasks`, `loops`), each charged to its
  budget. Only JSON data enters or leaves it. _Avoid_: agent, script (for a running loop).
  Distinct from what `ix-loop-detect` detects: an agent repeating itself.
- **Second-order loop** — a loop that runs, judges or writes other loops: it starts children
  with `run`, asks the host to judge a draft with `tasks.judge`, and can propose a draft to the
  store. It never accepts one.
- **Budget** (`ix_loop::Budget`) — what a loop may still spend: fuel (Lua instructions), calls
  to the semantic node, a deadline, and its depth (at most 3). A child's budget is **carved**
  out of its parent's, the lesser of what it asks for and what is left, and what it does not
  spend is refunded, so the root's budget bounds the whole tree. Calls are counted, not
  dollars: on a plan, nothing is billed per call.
- **Semantic node** (`ix_loop::SemanticNode`) — where a loop asks a model. `ClaudeCode` runs
  Claude Code headless on the person's plan (`claude -p`, no tools, no saved session; never
  `--bare`, which needs an API key); `Scripted` answers in tests.
- **Oracle** (`ix_loop::Task`) — a task family the host owns and checks (`lipogram`,
  `acrostic`), with instances the host can draw. A loop is judged on **hidden instances**:
  instances the host draws and has handed to no loop in the run, checked by the oracle, never
  by the loop's own claim. _Avoid_: test, grader (for something a model wrote).
- **Proposal** — a loop draft written to the store's `proposals/` by `loops.propose`. Only a
  person promotes it into the library, with `ix-loop accept`; nothing a loop can reach accepts
  (ADR-0011). _Avoid_: submission, PR.
- **Rope diagram** (`ix_knot::RopeDiagram`) — a knot as a person ties it: up to 8
  ropes, each a list of 2D control points (open with two ends, or closed), plus which
  rope passes over at each crossing (`O`/`U` letters per passage, `alternating`, or by
  height). IX smooths the points, finds the crossings, and lifts the rope where it
  passes in front. Distinct from a **braid word** (`ix_braid`), which is strands
  between two bars — the drawing of a plait, not of a tied knot.
- **Closure** (of a rope diagram) — the mathematical knot a tied knot becomes once each
  open rope's two ends are joined by an arc drawn outside and above everything else.
  A practical knot is not a mathematical knot until closed; the overhand closes into
  the trefoil `3_1`, the figure-eight into `4_1`. The **catalogue** (`ix_knot::catalog`)
  records each entry's closure, and a test checks the drawing's Jones polynomial against
  that of the closure's KnotInfo braid (writhe depends on the drawing, so it is not
  compared).

- **Stated folded state** (`ix-origami`) — a FOLD crease pattern with one folded frame whose
  `faceOrders` state the layer order. `ix-origami` checks it and never searches for one; the only
  one it derives is the **replay** of a folding sequence, which is checked like any other. The checks
  treat the sheet as having no thickness. A **thickness `t`** is the sheet's full thickness, in
  crease-pattern units. **Ply** is the most faces stacked at one point, so any stack is at least
  `ply · t` thick. A **panel** is a set of faces joined by flat joints. A **rigid stack** gives
  each panel one height, parallel to the sheet, and exists only if the stated order over
  overlapping panels has no cycle. A rigid-stack refusal means "no stack of parallel panels", not
  "cannot be made" (ADR-0007).
- **Folding sequence** — a sheet and the steps that fold it, in the order a diagram gives them
  (Yoshizawa–Randlett). It is the high level of the origami grammar: replaying it gives a stated
  folded state, the low level, which is what gets checked. A **step** is one operation of the
  sequence, named in the folder's vocabulary. _Avoid_: instructions, recipe, crease pattern (which
  is the result, not the sequence).
- **Landmark** — a named point of the paper (a corner, an edge's midpoint, the centre), used where
  it lies at the moment a step names it, not where it started. A step's **fold line** is built from
  landmarks by a Huzita–Justin axiom (through two points, one point onto another, one line onto
  another); coordinates are only a fallback. _Avoid_: reference point, vertex (a FOLD index).
- **Simple fold** — a fold that carries every layer on one side of its fold line onto the other
  side: in front for a valley, behind for a mountain. It is the only fold whose result needs no
  choice of layers.
- **Moving side** — the side of the fold line that a step carries over; the other side stays where
  it is. It is the side of the landmark or line the step names first (`A to C`: A's side;
  `AB to DC`: AB's side). A fold line through two landmarks names nothing that moves, so that step must name a
  landmark on the moving side, or it is refused. There is no default side.
- **Line** (of a step) — named by two points taken where they lie at that step: two corners (`AC`),
  or any two points joined by `-` (`mAB-mCD`). Its letter order is its direction: a fold that carries
  one line onto another lands the first direction on the second (`AB to AC` is the bisector at A).
  _Avoid_: edge, for a line that is not a side of the paper (an edge is a FOLD index).
- **`.origami` file** — a folding sequence written one statement per line, with `expect` lines.
  IX reads it, replays it and checks the result: a file that does not parse is refused with its
  line, and a file whose expectations fail is answered, not refused (ADR-0010).

- **Voice service** (`ix-voice`) — the local program that speaks text aloud (`piper-voice`, built
  on Piper, outside this workspace), reached over HTTP on 127.0.0.1. `ix-voice` is its client:
  `say`, `stop`, `status`, `voices`. Speech is streamed **by sentence**: the service plays one
  sentence while it synthesizes the next. Distinct from **voicings** (`ix-voicings`, chord shapes
  on a fretboard) (ADR-0013).

- **Probe** (`ixctl`) — a sampler that runs inside the control plane's process on a timer and
  publishes what it reads on its own channel `probe/<node>`. Its **kind** (`heartbeat@1`, `cpu@1`,
  `mem@1`, `mux@1`) is versioned and compiled into the binary; a **node** is one instance of a
  kind in the plane's tree, with an interval, an optional filter and an optional lease. A
  **mux** is a node with no sampler that carries its children's filtered samples, stamped with
  their source. A **lease** (`ttl_ms`) is counted from start, renewed by `probe.touch`, and takes
  the node's subtree out when it runs out. Distinct from the **prototype probes** (process per
  probe, PR #390) and from a **pipeline stage**. _Avoid_: sensor, monitor, agent.

- **Bookmark** (`ixctl`) — a named point in one instance's event sequence (`{name, epoch, seq, t,
  note}`), owned by the plane and kept in its state dir (`<name>.bookmarks.json`, or in memory
  with `--bookmarks memory`). Because the hub's `seq` is shared by every channel, one bookmark
  covers every pipe and the `ctl` lifecycle at one instant; a **replay** from it is a
  subscription that starts after that point, served from the ring only (a `gap` says when the
  ring no longer holds it). Distinct from a **checkpoint** (`ix-recover`, a run's published
  state) and from a **generation** (an apply). _Avoid_: snapshot, cursor, savepoint.

- **Link catch-up** (`ixctl`) — what a parent's peer link does when it resumes a peer's `ctl` /
  `svc/` subscription from the last seq it mirrored: a bounded **replay**, paid from the link's
  **replay allowance** (frames, bytes and time per link, refilled slowly, never reset by a
  reconnect). Past the allowance the link **jumps**: it subscribes live instead and marks the
  span it skipped on the mirrored `ctl` (`link.gap`, reason `jumped`, `from` / `to`, dated). A
  live start that misses nothing is no jump. The link's status tells **live** (both control
  subscriptions are past their replay: the peer says so with one **live frame**, asked for with
  `live: true`) from **reconciled** (the peer's probe list was applied this session and no wanted
  pipe is still opening); **degraded** is lifted only when both hold. Distinct from a **replay**
  from a bookmark (a consumer's) and from the **continuity markers** of a pipe (`live-start`,
  `dropped`, `overflow`). _Avoid_: resync, backfill, lag.

## Agent strategy measurement

- **Declarative agentic plan** — a description of intended work and dependencies,
  not admission or execution. The [bounded-plan entry point](docs/methodology/agentic-plan-entrypoint.md)
  anchors intervention, independent verification and parent resumption in a
  versioned data-only IXQL example; compiling its graph does not enforce its
  written requirements or prove the work happened.
- **Strategy baseline** — a matched comparison of A (Stef's direct dictation and usual
  human loop), B (Gaia prepares the prompt, Claude executes), and C (a supervised
  branch/leaves workflow). A is the reference control, not the presumed winner.
- **Trial** — one assigned strategy on one frozen task instance and initial state,
  including preparation, handoffs, every child, retries, verification and any required
  parent resumption, until acceptance or the declared stopping condition. A retry is
  not a new trial that erases a failure. A repeat is a separately assigned fresh trial.
- **Candidate validated** — the independent, predeclared candidate checks pass on the
  identified artifact. This does not establish that the blocked parent consumed it.
- **Parent unblocked** — the identified parent consumes the candidate, performs the
  previously blocked action, and reaches its predeclared result. A resume receipt,
  a child exit code or a green build alone is insufficient.
- **Accepted task** — one task meeting the frozen independent oracle, constraints
  and regression checks, including parent unblocked when required. Unit: binary
  0/1 per terminal trial; missing evidence is not an accepted success.
- **Human attention** — observed active human work attributable to the trial, in
  person-seconds, including dictation, reading, decisions and manual handoffs.
  Waiting or the duration of a voice call is not automatically attention.
- **Intervention** — a discrete human correction, clarification, approval or recovery
  after the initial assignment. **Clipboard handoff** is one manual transfer across
  a tool/session boundary; count it separately even if it is also an intervention.
- **Resource efficiency** — resources consumed for accepted work, reported separately
  as elapsed seconds, human person-seconds, interventions, handoffs and model usage.
  Include unsuccessful trials. No weighted intelligence or entropy score substitutes
  for these units, and tokens on a subscription are not actual marginal currency cost.
- **Construction cost** — resources used to build or tune a reusable workflow before
  its evaluated use. **Reuse cost** is the resource use of a frozen workflow on a new
  trial; amortization must name the actual number of uses and include failed uses.
- **Transfer evidence** — acceptance on distinct, previously unused real cases without
  case-specific workflow tuning. One micro-unblock demonstrates neither reusable
  transfer nor superiority over the other strategies.

Measurement rules, units, empty templates and the launch gate live in
[the three-strategy baseline protocol](docs/methodology/three-strategy-baseline.md).

## IX hosts and composable capabilities

These names describe the agreed vocabulary and proposed architecture, not a claim
that the corresponding inventory, packaging or renderer integration exists today.
Existing `ixctl` **probe** semantics above remain unchanged.

- **IX Node** — a logical host for IX capabilities and their instances. The initial
  convention is one IX Node per machine, not a verified deployment inventory or a
  permanent one-to-one constraint. Group the existing service and desktop surface
  under this logical host; this does not require a new daemon, merge their security
  boundaries, or grant one component the other's permissions. Distinct from a
  **task node** or **execution graph node**, which represents work in a graph, not
  the host where work runs.
- **Xlet** — a composable backend capability, independent of implementation language.
  Its **type** defines the capability contract; an **instance** is a configured,
  identified realization hosted by an IX Node. A Xlet need not own a separate
  process. Persistence is optional and must be explicit in its durability contract
  (what survives restart, where, and under whose ownership); the name alone implies
  neither durable state nor a particular lifecycle. Spelling: **Xlet**.
- **Observational Xlet** — a Xlet whose role is observation rather than mutation;
  a **sonde** (probe) is the observational specialization in this proposed model.
  Calling an existing `ixctl` probe a Xlet is a conceptual mapping, not evidence
  that a new Xlet runtime or adapter is implemented.
- **Observation** — source-attributed data with an observation timestamp and stated
  meaning; distinguish time observed from time received when they differ. An
  observation describes what was observed, not an instruction, permission, or proof
  of a broader outcome. Missing data is unknown, not automatically zero.
- **Channel** — the transport path carrying observations or other messages. It is
  neither the source capability nor the data itself, and delivery alone does not
  establish acceptance or successful execution.
- **Xlet API** — the capability's explicit interface. Query, configuration and
  subscription are distinct operations: reading a value, changing configuration
  and receiving updates are not interchangeable permissions. An instance need only
  expose the operations its contract supports; a channel is not its whole API.
- **Widget** — a generic presentation component, not specific to IX. A web widget
  may register a custom HTML element; that is a web capability, not a guarantee
  that the same DOM component runs in Godot, another 3D engine or an ASCII surface.
  Cross-surface presentation requires an appropriate renderer adapter.
- **IXget** — an IX-specialized widget presenting IX object identity, state and
  allowed actions. Distinct from a **Xlet** (backend capability) and an **IX Node**
  (logical host). There is no required one-to-one IXget/Xlet pairing: an IXget may
  compose several capabilities, and several IXgets may present the same object.
  Proposed 2D/3D/PWA/ASCII adapters reuse object references and shared authoritative
  state, not necessarily rendering code. A cross-surface drag transfers a reference,
  not a copied authoritative state; the destination rechecks permissions before
  reading or invoking actions. Adapter availability is not implied by the name.

## Conventions

See `CLAUDE.md` for the authoritative build/convention/discipline rules
(Karpathy 4 Rules, Cherny loops, tracer-bullets, the certainty-binding rule).

## Cloud delivery vocabulary

- **Cloud mandate** — one explicit repository/issue-scoped task, with reviewable scope and evidence requirements. A **run** is one execution attempt in GitHub Actions. Acknowledged, blocked, reviewing and completed are different states; unknown is not success. IX #570 is a draft prototype, not live dispatch.
- **Cloud handoff** — durable issue/PR/run/SHA record of the outcome, tests, unresolved findings and suggested next step. **Wayfinder** reconciles that map across sessions and reveals uncertainty; it is not a new scheduler or an authorization grant.
- **Deep module** — concentrates behavior behind a small interface, measured by leverage and locality, not code length. A **seam** is the location of a module's interface; an **adapter** satisfies the interface. See Matt Pocock's [codebase-design](https://github.com/mattpocock/skills/tree/main/skills/engineering/codebase-design). Select relevant pinned skills and record actual availability/use on ephemeral runners, rather than assuming user-level plugins are installed.
- **Mutation testing** — tests challenged by deliberate behavioral changes; killed, survived, uncovered and timeout are distinct outcomes. Rank critical domain invariants above score maximization. **Adversarial review** requires independent counterexamples and evidence, not a second model's approval alone.
- **Provenance join** — analytical association of records by explicit source identity and Git commit. Missing matches or different references are retained and labeled, never treated as current measurements. DuckDB and IX lenses remain advisory analytics, not authority. See GA #997.
