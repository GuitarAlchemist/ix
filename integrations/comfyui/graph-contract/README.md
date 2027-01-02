# Experimental graph import and unified IR (R03/R04)

Standalone Rust package (not an installed backend). Uses existing native IX
pipeline and actual registry; no duplicate core or effect dispatch. Two commands:

    cargo build --locked --manifest-path integrations/comfyui/graph-contract/Cargo.toml
    integrations/comfyui/graph-contract/target/debug/ix-comfy-importer ROOT API_JSON SOURCE_SHA CATALOG_JSON CATALOG_SHA [TIMING_JSON TIMING_SHA]
    integrations/comfyui/graph-contract/target/debug/ix-graph-ir ix-yaml ROOT YAML SOURCE_SHA
    integrations/comfyui/graph-contract/target/debug/ix-graph-ir ix-catalog ROOT YAML SOURCE_SHA
    integrations/comfyui/graph-contract/target/debug/ix-graph-ir comfy ROOT MANIFEST MANIFEST_SHA SOURCE_SHA CATALOG_SHA API_JSON CATALOG_JSON

ROOT is an absolute local controlled directory; paths are relative,
symlinks and path traversal rejected. Every byte digest is SHA-256.
API-format only, max 256 nodes and 4 MiB/input; UI wrappers, unknown ports,
cycles, incompatible concrete types, ambiguous unsupported values and
duplicate JSON keys rejected. Full catalog is a class-keyed ComfyUI
object_info snapshot; optional explicit output-only schema is:

    {"schema":"ix.comfy.output-types-only.v1","classes":[{"class":"Example","outputs":["FLOAT"]}]}

Target types are unknown in output-only imports, never invented. Dynamic
Combo V3 active branches are checked; polymorphic types are not verified
by this bounded importer. Generic source/catalog pins prove bytes and
structural consistency, not provenance authentication; public Comfy IR
therefore remains partial. It cannot by itself authorize resource
preparation, dispatch or execution. Original values are omitted from the
IR, though port, class and dependency names are retained.

Optional caller-pinned timings (not independently authenticated):
ix.comfy.node-timing-trace.v1 with workflow_sha256, source
caller-pinned-local-instrumentation, and nodes mapping IDs to started_ms
and finished_ms integer fields; complete intervals permit a weighted DAG
path. Incomplete intervals stay unknown. Whole-workflow span witness
ix.comfy.workflow-span.v1 with the same source and workflow_sha256 and
workflow_execution_ms is not node timing. No live collector.

IX YAML uses actual PipelineSpec::from_yaml_str and native lower with
linked registry, building but never executing the imported stages.
Required typed fields are checked when declared; missing output schemas
or unresolved params remain partial. No anchors, aliases, tags, merges,
multi-document or block-scalar syntax; bounded experimental subset.
Use --audit before either IR command to emit real analysis DAG levels and
cache results around the same result. Imported nodes executed is zero.

The common IR is ix.graph.ir.v1. Its canonical digest is compact sorted
UTF-8 JSON without canonical_sha256, distinct from raw-file hash. Source
baseline is public IX revision b5ecdae90b0c6450d8514486cd7147c37f672462, not
an attestation of arbitrary binary builds. Effect classification is
conservative: reviewed deterministic IX compute, known external effects,
and unknown; no execution authorization. Review separately.

Synthetic tests use the actual binaries:
    python integrations/comfyui/graph-contract/tests/test_importer.py
    python integrations/comfyui/graph-contract/tests/test_ir.py

Optional IX_IMPORTER_BIN and IX_IR_BIN environment variables select local
build artifacts. Native registry build can be substantial; cache locally.
