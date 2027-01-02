# IX nodes for ComfyUI

[Français](README.fr.md)

ComfyUI custom nodes that ask IX for the maths and only draw what comes back.
Why the pack lives here and talks to IX this way: [ADR-0009](../../docs/adr/0009-comfyui-extension-lives-in-ix.md).

| Node | Category | IX tool | Gives |
| --- | --- | --- | --- |
| `IXKnotControl` | IX/knots | `ix_knot` | a catalogue rope knot as ControlNet lineart + depth, and its summary |
| `IXBraidControl` | IX/knots | `ix_braid` | a braid word (`s1 s2^-1` is a sailor's plait) as lineart + depth that tile vertically |
| `IXSpectrogram` | IX/analysis | `ix_spectrogram` | an STFT summary of a short clip (mono or stereo, 8–48 kHz, at most 5 s) |

The knot summary carries the knot's names (English and French), its family,
its Ashley Book of Knots number, the knot its ends close into (`3_1`, `4_1`),
its crossings, writhe and Jones polynomial, and the rope's clearance in rope
diameters. Every summary carries the SHA-256 of the `ix-mcp` that produced it.

## Install

```sh
cargo build --release -p ix-agent --bin ix-mcp
python integrations/comfyui/install.py --binary target/release/ix-mcp      # ix-mcp.exe on Windows
python integrations/comfyui/install.py --binary target/release/ix-mcp \
    --custom-nodes /path/to/ComfyUI/custom_nodes
```

The first command puts the build in `ix_comfyui/bin/` with its hash beside
it; the second does the same and copies the pack into ComfyUI. It refuses to
replace an `ix_comfyui` folder that is already there — remove it first. After
rebuilding `ix-mcp`, install again: the pack refuses a binary whose bytes no
longer match the recorded hash.

The nodes need numpy and Pillow, which ComfyUI already has.

## Install from a release

A release is tagged `comfyui-knots-v*` and carries one archive per platform,
each the pack with its own `ix-mcp` already installed:
`ix_comfyui-windows-x64.zip`, `ix_comfyui-linux-x64.tar.gz` and
`ix_comfyui-macos-arm64.tar.gz`, plus `SHA256SUMS`. The
[release workflow](../../.github/workflows/comfyui-release.yml) builds and tests
each archive as it will be unpacked, and creates the release as a **draft**:
it is public only once someone publishes it by hand.

```sh
sha256sum -c --ignore-missing SHA256SUMS
gh attestation verify ix_comfyui-linux-x64.tar.gz --repo GuitarAlchemist/ix
tar -xzf ix_comfyui-linux-x64.tar.gz -C /path/to/ComfyUI/custom_nodes
```

On Windows, extract the zip into `ComfyUI\custom_nodes\` so that the folder is
`custom_nodes\ix_comfyui`. The attestation shows the archive came from this
repository's workflow; the pack's own hash check still only catches a binary
replaced by accident. The macOS build is for Apple silicon and is neither
signed nor notarized.

## What the pack will and will not do

- The original drawing-node bridge runs only `ix_comfyui/bin/ix-mcp`, only while its hash matches, and only
  the tools `ix_spectrogram`, `ix_braid` and `ix_knot`. No node input is a
  path, an executable or a tool name.
- Each node execution starts one `ix-mcp`, with an environment stripped to
  `SYSTEMROOT`, `WINDIR`, `TEMP` and `TMP`, in `ix_comfyui/run/`, and kills it
  after 30 s.
- Inputs are checked before IX starts: image sizes 256–1024 × 256–2048, knot
  ids of `a-z`, `0-9` and `-`, braid words of at most 200 characters, clips of
  at most 5 s.
- The hash catches a binary replaced by accident. It is not a defence against
  someone who can write to the pack.

## Tests

```sh
python -m pip install numpy pillow
python integrations/comfyui/install.py --binary target/debug/ix-mcp
python -m unittest discover -s integrations/comfyui/tests -v
```

CI runs exactly this (the `comfyui-pack` job). The tests of ComfyUI's own
types — `AUDIO` in, `IMAGE` out — need torch and skip without it; run them
with ComfyUI's Python to cover those too.

## Fixed IX pipeline node (R01 prototype)

`IXPipeline` is a CPU-only, bounded, read-only analysis node, not a general
MCP tool proxy. Its one string input is a JSON array of 1–1024 finite real
numbers in ±1e9 (32 KiB maximum). No graph, tool name, executable, remote
endpoint, shell command, asset name, or path is accepted as input.

It builds the one permitted DAG, `stats-spread-v1`:

1. `samples`: `ix_stats({"data": values})` (population statistics).
2. `spread`: `ix_distance` with two explicit references to the first
   step's min/max and two references to its mean; metric `euclidean`.
   This is the distance of the extreme values from the mean, not standard
   deviation. It is a simple two-node example of a real dependency.

The pack's own hash-checked `ix-mcp` is used for all three calls:
`ix_node_catalog` → `ix_pipeline_validate` → `ix_pipeline_run`.
The selected tool schemas, actual approval reports (gated Tier 1 for
both inner tools), exact graph/order, cache policy, lineage, and result
shape must agree. The outer `ix_pipeline_run` is a Tier 2 orchestrator
(the underlying runner supports cache writes); this fixed graph has no
asset names and no cache. Any warnings, missing or unexpected schema,
ungated/blocked steps, timeouts, wrong result shapes, wrong lineage,
or binary digest mismatch fail closed. Budget: 30 seconds total, response
cap 4 MiB per MCP call, stderr cap 128 KiB. No automatic retries. The
general `bridge.call_tool` still refuses the pipeline tools; the new
transport admits only the exact generated shape.

Output sockets are `results_json` and `receipt_json` (strings). Both are
also emitted as UI text so a terminal node can expose them in job history.
The latter contains the full fixed spec, selected runtime catalog,
validation and run/lineage, elapsed time, installed binary SHA-256 and
SHA-256 of the canonical JSON bytes of each payload (sorted keys,
compact UTF-8, no NaN; pack canonicalization, not RFC 8785).
Hashes bind artifacts for replay checking, not an external signature
or verification of arbitrary claims. The Python side validates shape
and simple magnitude invariants; the numerical computation is IX Rust.
The binary fingerprint guards accidental replacement, not a writable
pack or malicious privileged local administrator. Cache is disabled
on this node so each execution returns fresh timings.

The API-format example is `examples/ix_pipeline_stats_api.json`, supplied
for a separately approved isolated CPU experiment. This integration does
not provide or enable a live HTTP submit command. The CPU tests exercise
the direct node entry point using the actual IX executable; they do not
start ComfyUI or submit a workflow.

Run tests (same isolated repo and binary installation as above):
```sh
python -m unittest discover -s integrations/comfyui/tests -p test_pipeline.py -v
```

For [1,2,3,4], independent test oracle: mean 2.5, min/max 1/4,
median 2.5, population variance 1.25, std sqrt(1.25), distance sqrt(4.5).
Replaying a pure node is safe; it does not authorize any other pipeline.


## Experimental interoperability contracts (R02–R04)

See [DESIGN.md](DESIGN.md) and [ROADMAP.md](ROADMAP.md). These standalone
analysis tools are not installed into ComfyUI and do not register a live
backend with IX. They depend on the existing native IX pipeline/registry
crates. The public implementation contains synthetic fixtures only:

- [forward-coupon](forward-coupon/README.md): read-only recorded CPU
  history/receipt checks, independent numerical oracle and synthetic
  media artifact replay. HTTP POST exists only in the explicit
  `fixture-http` development feature for the synthetic loopback test.
- [graph-contract](graph-contract/README.md): API-format graph import,
  native IX YAML parsing/lowering, normalized shared IR and measurement
  checks. Caller-pinned Comfy provenance remains partial rather than
  claiming independent attestation.
- [resource-gate](resource-gate/README.md): preparation-only, no grants.
- [variant-evaluator](variant-evaluator/README.md): deterministic
  comparison, review/HOLD only, synthetic fixtures.

No model weights, real recorded workflows or receipts, logs, machine
paths or artifacts are included. No automatic execution or stable
promotion is enabled by these additions.
