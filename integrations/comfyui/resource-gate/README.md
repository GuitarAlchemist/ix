# ComfyUI resource preparation gate

A standalone native Rust **dry-run preparation** coupon for the shared
`ix.graph.ir.v1` graph. This crate is not a service, a ComfyUI client, a
scheduler, or a grant mechanism. It does not run workflows, POST requests,
load models, touch GPUs, or modify a backend. A receipt always states
`execution_authorized=false`, `executed=false`, `max_run_grants=0` and
`promotion=hold`; a real future dispatch would need its own authorization,
resource reservation and fresh recheck.

The existing IX `StageGate` seam is instantiated with a gate that denies
every stage in this preparation coupon. The actual IX approval middleware
classifies the unknown `comfy_submit` action as Tier Three (explicit
approval); no approval rules are changed or bypassed.

## Inputs and boundaries

Four independently hash-pinned JSON documents, each a regular file ≤1 MiB:

- Shared graph `ix.graph.ir.v1`, raw SHA-256 and canonical digest (compact,
  sorted-key JSON excluding the canonical digest field). Only a verified
  Comfy graph, explicit known compute nodes, verified ports, typed acyclic
  edges and an exact pinned topology can qualify. Unknown or
  external-declared effects, including a local MCP bridge or output-writing
  node, do not automatically qualify. Known effectful classes are rejected even if a caller mislabels their effect as compute.
- `ix.comfy.resource-policy.v1`: pins backend, host ID, version, device,
  storage volume ID, catalog, capabilities, exact source and canonical graph,
  audited compute kinds, cost evidence and exact model/provenance digests.
- `ix.comfy.resource-observation.v1`: same identities, observation time,
  RAM and disk bytes, GPU free and total MiB, idle queue and active GPU
  jobs, offline and partner-node-disabled flags, model digests and evidence
  digest.
- `ix.comfy.resource-plan.v1`: all three raw input pins, canonical graph,
  exact identity, budget, deadline, estimated wall time, cost evidence and
  model digests/provenance; no execution authorization.

JSON duplicates, missing fields, untrusted or future timestamps, unknown
costs, ambiguous units, wrong snapshots or host/device/volume, active GPU
jobs, queue activity and invalid effects fail closed. The initial coupon
requires GPU free memory ≥12,000 MiB and CPU to report zero GPU memory;
policy and plan can impose stricter limits. RAM/disk minima ≥1 GiB,
observation age ≤30 s, max wall time ≤1 hour, maximum one proposed run,
zero paid/external calls and no auto-promotion.

The caller must obtain trust pins independently outside the untrusted input
set. SHA-256 verifies integrity, **not authenticity**. No signed collector,
resource reservation, backend dispatch-time enforcement, or generic external
effect approval exists here. `fixture` mode is synthetic and produces
fixture-prepared only; historical observations always fail. `live` mode
checks the supplied clock against the local system clock and, if the caller
has independently trusted the inputs, can return a preparation receipt,
not an execution token. An actual host can change between preparation and
dispatch. This prototype does not perform live telemetry collection.

## Build and tests

From the repository root:

```sh
cargo build --locked --manifest-path integrations/comfyui/resource-gate/Cargo.toml
python integrations/comfyui/resource-gate/test_gate.py
```

The native CLI usage is:

```text
prepare IR IR_SHA POLICY POLICY_SHA OBS OBS_SHA PLAN PLAN_SHA NOW_UNIX_MS fixture|live|historical
```

Output is a deterministic JSON receipt with canonical SHA-256; exit 0 is
preparation only, 3 refusal, 2 usage. The tests build entirely synthetic
CPU/GPU inputs in temporary directories, compare receipt hashes and check
positive and negative cases. To use a custom Cargo target directory set
`IX_COMFY_RESOURCE_GATE_BIN` to the binary path. The Python harness is only
a test oracle; admission decisions and receipts are Rust. No test contacts
ComfyUI, installs a model, reads user history or submits an executable job.

The current IR format is tied to the public IX source baseline encoded in
its provenance. Update that shared contract and associated tests together,
not by dropping the source pin or accepting arbitrary hashes.
