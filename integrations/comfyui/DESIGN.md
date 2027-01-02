# IX–ComfyUI interoperability: design

**Status:** experimental; design and verification contracts. The native ComfyUI backend is not enabled by installing this package. Unknown or incomplete evidence is not execution authority.

## Goals and boundaries

IX should compose deterministic analysis, declared effects, evidence collection and agent-proposed experiments without replacing ComfyUI's model execution engine. ComfyUI should remain the visual and generative execution environment. The existing extension's mathematics stay in Rust; Python supplies a small, typed bridge to the pinned `ix-mcp` process. Code Atlas is a potential read-only consumer of graph and receipt projections, not a privileged executor.

The first supported slice is a fixed statistics workflow and the analysis/verification of API-format ComfyUI graphs. Arbitrary custom nodes, UI-format workflow exports, arbitrary executable/path/URL inputs, arbitrary remote execution, automatic installation, paid partner nodes and automatic promotion are outside this slice. A graph can be inspected even when it may not be admitted for execution.

## Architecture

```text
ComfyUI API JSON  ─┐
                  ├─ typed import & validation ── ix.graph.ir.v1
IX pipeline YAML ─┘                               │
                                                  ├─ graph/critical-path analysis
                                                  ├─ effect + resource admission ── prepared intent
                                                  │       │ (explicit authority)
                                                  │       └─ bounded backend adapter ── ComfyUI
                                                  │                                      │
                                                  │                           IXPipeline → ix-mcp
                                                  │                                      │
                                                  └── receipts/verification ←───────────┘
                                                          │
                                                comparison + review only
                                                          │
                                                   Atlas projection
```

### Common graph model

Use a versioned, normalized intermediate representation (`ix.graph.ir.v1`) with origin format, separately pinned source and catalog bytes, node identity, typed ports when known, dependency edges, topological layers and explicit effect classification. Preserve unknown information instead of inventing an output type or coercing incompatible ports. The IX YAML path uses the native parser/lowering and skill registry; the ComfyUI path checks the API-format graph and versioned `object_info` signatures, including supported conditional input branches. No imported node executes during analysis.

A hash over deterministic canonical IR identifies exactly the analyzed contract. Source hashes identify original bytes and are distinct from canonical graph hashes. Stable identity is not equivalent to semantic or pixel equivalence. A catalog acquired for one run must not silently certify another version. Partial catalogs remain partial; incomplete type information inhibits execution admission. An unknown custom node or external effect is not a free compute node.

### Backends and effects

A backend is a versioned adapter with a bounded input/output contract and an explicit effect class. Read-only import, catalog inspection, validation and comparisons are separate from job submission. A ComfyUI submit is an external effect; invoke it only after the existing IX authority mechanism admits the exact action. The experimental preparation gate issues **no grant**. It validates a caller-pinned graph, backend identity, version, model provenance, cost/budget policy and a fresh trusted observation on the target machine. CPU and GPU modes remain distinct. Missing, stale, contradictory or unknown observations fail closed. Available VRAM/RAM/disk floors are different from measured consumption ceilings; no default estimate is a demonstrated capacity.

A future production dispatch must atomically bind a single-use effect intent with the exact workflow, backend, resource observation, budget and authorization. Commit intent before POST. Reconcile with a caller-specified prompt identifier and matching client/graph identity. A lost response is not permission to submit again. If the outcome cannot be established, remain HOLD. A durable local intent gives local at-most-once behavior under stated storage assumptions, not distributed exactly-once. Recovery, concurrency, server restarts, cancellation and expiry must be separately qualified.

### Receipts and evidence

A receipt binds source/workflow/catalog hashes, execution ID, backend/tool/model versions, original input digest, terminal status and artifacts with hashes. Retain raw witnesses privately where needed for independent reproduction. A receipt is not a signature or physical certification unless that stronger provenance is separately established. A validation receipt checks an imported contract; it is not an execution receipt. A receipt from a local HTTP fixture must be labeled fixture, and a historical replay must be labeled recorded, not live.

Resource samples state measurement scope: device-wide VRAM vs allocation by the process; working set vs commit; physical disk reads vs process reads; whole pipeline span vs individual node duration. Unknown costs are null/unmeasured. Do not compute a weighted critical path from missing times. A video artifact's frame count, bounds, codec and hash establish structure/integrity, not visual quality. Claim quality only with an appropriate independent same-case evaluation. Reject unsafe artifact paths, output traversal, malformed payloads, wrong prompt IDs, missing history and terminal errors.

### Variants and agent collaboration

A proposal names the baseline digest, restricted patch, experimental budget and intended metric. The target deterministic evaluator verifies both terminal witnesses, comparable invariants and independent quality evidence against the declared policy. The present public prototype only validates caller-pinned declarations and their case/artifact bindings; it neither reads raw terminal or quality witness files nor authenticates the claimed evidence. Unknown metrics or a nonterminal candidate remain HOLD. A permissible candidate is **review-only**; it never grants authority to run a new job, modify a stable deployment or publish data. Keep successful and rejected hypotheses with reproducible evidence. Agents propose improvements, specialized instruments measure them, and the authority boundary remains explicit. No LLM judgment can override an invariant, fabricate a missing measurement or waive a resource guard.

## Security, reproducibility, portability

- Use source and artifact digests; restrict loopback and fixed approved capabilities in initial prototypes. Model registries and arbitrary remote endpoints are not implicitly trusted.
- Retain the existing ComfyUI extension's allowlist and executable identity checks (ADR-0009). An integrity hash does not create a security boundary against an actor able to rewrite both code and metadata.
- Keep actual private workflows, raw frame/video files, local machine identifiers, user paths and histories out of the public repository. Publish source code, synthetic fixtures, contract documentation and reproducible tests only.
- No automatic CPU/GPU dispatch from UI inspection. Dry-run approval must read as preparation, not authorization. No persistent background service is introduced by the experimental code.
- Relative/reproducible source dependencies, bounded inputs/responses, consistent terminology and native IX commands are preferred. Do not duplicate the core compiler or math in Python/TypeScript.

## Verification matrix

| Contract | Positive test | Required rejection |
|---|---|---|
| Graph import | API JSON and native IX YAML normalize | malformed shape, duplicate ID, cycle, dangling link, type mismatch, invalid conditional choice |
| Provenance | exact source/catalog/artifact digest | changed byte, stale or wrong catalog, unknown lineage |
| Admission | valid preparation on synthetic trusted observation | partial catalog, unknown effect, active GPU, insufficient free resources, stale/forged snapshot, impossible budget |
| Dispatch/recovery | single authorized CPU job; matching terminal history | duplicate POST, lost response without matching history, mismatched prompt/client/graph |
| Artifact validation | decoded structure + pinned bytes | traversal, symlink escape, wrong media shape, invalid or failed history |
| Comparison | equivalent parameters except allowed patch, independent quality evidence | different prompt/seed, absent metric, regression, unsupported claim |

## Design decisions and records

The project intentionally separates dataflow DAGs from durable effect state machines. DAGs describe dependencies and pure computations; a small state machine describes intention, admission, submit, reconciliation, terminal evidence and review. Petri nets may be useful if resource/concurrency arbitration grows beyond a single machine; they are not required for the first adapter. A generalized backend registry should follow actual use cases and existing IX approval/recovery contracts rather than introducing a second orchestration engine.

See also [ADR-0009](../../docs/adr/0009-comfyui-extension-lives-in-ix.md) and the native [IX DAG documentation](../../docs/pipelines/dag-execution.md). This document defines the intended boundary, not a claim that every future item is implemented or activated.
