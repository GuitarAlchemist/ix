# Experimental forward evidence coupon (R01/R02)

Standalone Rust using native IX analysis DAG. No live ComfyUI submission
command, service, arbitrary model or GPU adapter. Default binary supports
only read-only replay: synthetic media contract and recorded fixed
IXPipeline statistics/history receipt.

    cargo build --locked --manifest-path integrations/comfyui/forward-coupon/Cargo.toml
    integrations/comfyui/forward-coupon/target/debug/ix-comfy-forward-coupon cpu-replay WORKFLOW SHA CATALOG SHA STATS SHA HISTORY SHA MCP_SHA IX_CATALOG_SHA IX_VALIDATION_SHA PROMPT_UUID CLIENT_UUID

CPU replay requires independently supplied local byte pins, exact fixed
stats graph, catalog, CPU-only metadata, history prompt/client/graph
binding and zero Comfy cache hits. Checks IX receipt/spec/catalog/
validation/run digests, result lineage and independent mean/variance/
spread oracle. Caller-pinned data is not authenticated runtime telemetry.
No server, process or device identity is certified. No write or network
effect. A receipt says recorded-read-only and cannot authorize execution.

The bounded original loopback synthetic fixture adapter is available only
with development feature fixture-http. It uses invented fixture classes,
synthetic counters and ffmpeg-generated test clips, verifies graph and
artifact structure and rejects ambiguous lost responses rather than
retrying submission. It is not a real ComfyUI endpoint adapter. Do not
use against an actual ComfyUI server.

    cargo build --locked --manifest-path integrations/comfyui/forward-coupon/Cargo.toml --features fixture-http
    python integrations/comfyui/forward-coupon/test_bridge.py
    python integrations/comfyui/forward-coupon/test_cpu_coupon.py

Tests require Python 3; the fixture media tests require ffmpeg and
ffprobe. IX_FORWARD_BIN overrides the executable path. No real receipts,
model data, local runtime paths or captured clips are stored in this
package. Explicitly approved live CPU integration and recovery require a
separate backend implementation/admission review.
