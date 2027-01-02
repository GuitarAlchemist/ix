"""One bounded, read-only IX pipeline; no caller-provided tool, graph, path, or binary."""
import hashlib
import json
import re
import subprocess
import threading
import time
from pathlib import Path

from . import bridge
from .bridge import IxBridgeError

PIPELINE_ID = "stats-spread-v1"
MAX_INPUT_BYTES = 32 * 1024
MAX_SAMPLES = 1024
MAX_ABS = 1e9
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_STDERR_BYTES = 128 * 1024
BUDGET_S = 30.0
ORDER = ["samples", "spread"]
STEP_TOOLS = {"samples": "ix_stats", "spread": "ix_distance"}
REQUIRED = {"ix_stats": {"data"}, "ix_distance": {"a", "b", "metric"},
            "ix_node_catalog": set(), "ix_pipeline_validate": {"steps"}, "ix_pipeline_run": {"steps"}}


def _refuse_constant(value):
    raise ValueError("Non-finite JSON constant: " + value)


def _strict_object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key: " + k)
        result[k] = v
    return result


def canonical_bytes(value):
    """Pack-defined canonical JSON bytes (not RFC 8785); used for receipts."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _parse_samples(samples_json):
    if type(samples_json) is not str or len(samples_json) > MAX_INPUT_BYTES:
        raise ValueError("Expected bounded JSON string")
    if len(samples_json.encode("utf-8")) > MAX_INPUT_BYTES:
        raise ValueError("JSON input exceeds byte budget")
    try:
        values = json.loads(samples_json, parse_constant=_refuse_constant,
                            object_pairs_hook=_strict_object)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Expected a JSON array of finite real numbers") from exc
    if type(values) is not list or not 1 <= len(values) <= MAX_SAMPLES:
        raise ValueError(f"Expected 1..{MAX_SAMPLES} samples")
    if any(type(x) not in (int, float) or not -MAX_ABS <= x <= MAX_ABS for x in values):
        raise ValueError(f"Expected finite numeric samples in [-{MAX_ABS:g},{MAX_ABS:g}]")
    return values


def _fixed_spec(values):
    # No user fields enter node ids, arguments keys, refs, tool names, or graph structure.
    return {"steps": [
        {"id": "samples", "tool": "ix_stats", "arguments": {"data": values}},
        {"id": "spread", "tool": "ix_distance",
         "arguments": {"a": ["$samples.min", "$samples.max"],
                       "b": ["$samples.mean", "$samples.mean"], "metric": "euclidean"},
         "depends_on": ["samples"]},
    ]}


def _bounded_response(argv, messages, timeout):
    """Concurrently drain pipes, kill on byte/time limits. Nothing goes to shell."""
    payload = b"".join(canonical_bytes(m) + b"\n" for m in messages)
    if len(payload) > MAX_INPUT_BYTES + 4096:
        raise IxBridgeError("MCP request exceeds budget")
    bridge.RUN_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=bridge.RUN_DIR,
                            env=bridge._minimal_env(),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    chunks = {"stdout": bytearray(), "stderr": bytearray()}
    errors = []

    def kill():
        try:
            proc.kill()
        except OSError:
            pass

    def read_stream(name, stream, cap):
        try:
            while block := stream.read(8192):
                if len(chunks[name]) + len(block) > cap:
                    errors.append(f"{name} exceeded {cap} bytes")
                    kill()
                    return
                chunks[name].extend(block)
        except OSError:
            errors.append(f"{name} read failed")
            kill()
        finally:
            stream.close()

    def write_stream():
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except OSError:
            errors.append("stdin write failed")
            kill()

    workers = [
        threading.Thread(target=read_stream, args=("stdout", proc.stdout, MAX_RESPONSE_BYTES), daemon=True),
        threading.Thread(target=read_stream, args=("stderr", proc.stderr, MAX_STDERR_BYTES), daemon=True),
        threading.Thread(target=write_stream, daemon=True),
    ]
    for worker in workers:
        worker.start()
    end = time.monotonic() + timeout
    try:
        proc.wait(timeout=max(0.0, end - time.monotonic()))
        for worker in workers:
            worker.join(timeout=max(0.0, end - time.monotonic()))
        if any(worker.is_alive() for worker in workers):
            raise IxBridgeError("MCP streams did not close within budget")
    except subprocess.TimeoutExpired as exc:
        raise IxBridgeError("MCP timeout; killed without retry") from exc
    finally:
        if proc.poll() is None:
            kill()
            proc.wait()
    if errors:
        raise IxBridgeError("; ".join(errors))
    if proc.returncode:
        raise IxBridgeError(f"MCP process returned {proc.returncode}")
    return bytes(chunks["stdout"])


def _rpc(tool, arguments, binary_sha, deadline):
    # Private helper, reachable only with the statically generated requests below.
    # The general bridge.call_tool allowlist remains unchanged.
    if tool not in ("ix_node_catalog", "ix_pipeline_validate", "ix_pipeline_run"):
        raise IxBridgeError("Unexpected pipeline transport operation")
    if tool == "ix_node_catalog":
        if arguments != {}:
            raise IxBridgeError("Catalog inputs refused")
    else:
        try:
            values = _parse_samples(canonical_bytes(arguments["steps"][0]["arguments"]["data"]).decode())
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise IxBridgeError("Pipeline shape refused") from exc
        if canonical_bytes(arguments) != canonical_bytes(_fixed_spec(values)):
            raise IxBridgeError("Unapproved pipeline shape")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise IxBridgeError("Pipeline total timeout before call")
    path = bridge.verify_binary(sha256=binary_sha)
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "ix-comfyui-pipeline", "version": "0.1.0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": tool, "arguments": arguments}},
    ]
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise IxBridgeError("Pipeline total timeout before call")
    raw = _bounded_response([str(path)], messages, remaining)
    replies = {}
    try:
        for line in raw.decode("utf-8").splitlines():
            m = json.loads(line, parse_constant=_refuse_constant, object_pairs_hook=_strict_object)
            if not isinstance(m, dict) or m.get("jsonrpc") != "2.0":
                raise ValueError("Invalid JSON-RPC envelope")
            if "id" not in m:
                continue
            if type(m["id"]) is not int or m["id"] not in (1, 2) or m["id"] in replies:
                raise ValueError("Unexpected or duplicate response id")
            if "error" in m or type(m.get("result")) is not dict:
                raise ValueError("MCP response error")
            replies[m["id"]] = m["result"]
        if set(replies) != {1, 2} or replies[1].get("protocolVersion") != "2024-11-05":
            raise ValueError("Missing initialize or tool result")
        result = replies[2]
        if result.get("isError", False) is not False:
            raise ValueError("MCP reports tool failure")
        parts = result.get("content")
        if type(parts) is not list or len(parts) != 1 or parts[0].get("type") != "text":
            raise ValueError("Expected a single text payload")
        body = json.loads(parts[0]["text"], parse_constant=_refuse_constant, object_pairs_hook=_strict_object)
        if type(body) is not dict:
            raise ValueError("Result is not an object")
        return body
    except (ValueError, TypeError, AttributeError, KeyError, UnicodeError, RecursionError) as exc:
        raise IxBridgeError(f"{tool}: invalid MCP response ({exc})") from exc


def _check_catalog(catalog):
    try:
        nodes = catalog["nodes"]
        if type(nodes) is not list or type(catalog["count"]) is not int or catalog["count"] != len(nodes):
            raise ValueError("Bad catalog count")
        selected = {}
        for tool, required in REQUIRED.items():
            matches = [n for n in nodes if n.get("name") == tool]
            if len(matches) != 1:
                raise ValueError("Missing or duplicate tool: " + tool)
            node = matches[0]
            approval = node["approval"]
            expected_tier = "tier_two" if tool == "ix_pipeline_run" else "tier_one"
            expected_kind = "edit_in_project" if tool == "ix_pipeline_run" else "read"
            if (node["gated"] is not True or approval["effect"] != "auto_approved"
                    or approval["tier"] != expected_tier or approval["action_kind"] != expected_kind):
                raise ValueError("Tool admission changed: " + tool)
            if set(node["required_inputs"]) != required:
                raise ValueError("Changed required inputs")
            schema = node["input_schema"]
            props = schema["properties"]
            if schema["type"] != "object" or set(schema.get("required", [])) != required or set(props) != required:
                raise ValueError("Changed input schema")
            if "steps" in required and (props["steps"]["type"] != "array" or props["steps"]["items"]["type"] != "object"):
                raise ValueError("Changed pipeline steps schema")
            for field in required - {"metric", "steps"}:
                if props[field]["type"] != "array" or props[field]["items"]["type"] != "number":
                    raise ValueError("Changed numeric-array schema")
            if "metric" in required and (props["metric"]["type"] != "string" or "euclidean" not in props["metric"]["enum"]):
                raise ValueError("Changed metric schema")
            selected[tool] = node
        return selected
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise IxBridgeError(f"Catalog refused: {exc}") from exc


def _check_validation(validation):
    try:
        if (validation["valid"] is not True or validation["errors"] != []
                or validation["warnings"] != [] or validation["execution_order"] != ORDER
                or validation["approval"]["verdict"] != "auto_approved"
                or validation["approval"]["max_gated_tier"] != "tier_one"
                or validation["approval"]["gated_steps"] != 2 or validation["approval"]["ungated_steps"] != []):
            raise ValueError("Validation not clean or not gated")
        reports = validation["steps"]
        if type(reports) is not list or len(reports) != 2:
            raise ValueError("Unexpected validator step count")
        for i, report in enumerate(reports):
            if (report["id"] != ORDER[i] or report["tool"] != STEP_TOOLS[ORDER[i]]
                    or report["index"] != i or report["gated"] is not True
                    or report["tier"] != "tier_one" or report["effect"] != "auto_approved"):
                raise ValueError("Validation report does not match fixed graph")
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise IxBridgeError(f"Validation refused: {exc}") from exc


def _finite_number(value):
    return type(value) in (float, int) and -1e20 <= value <= 1e20


def _check_result(run, values):
    try:
        if run["execution_order"] != ORDER or run["cache_hits"] != []:
            raise ValueError("Wrong execution order/cache policy")
        if run["cache_keys"] != {"samples": None, "spread": None}:
            raise ValueError("Unexpected cache keys")
        durations = run["durations_ms"]
        if set(durations) != set(ORDER) or any(type(x) is not int or x < 0 or x > BUDGET_S * 1000 for x in durations.values()):
            raise ValueError("Invalid durations")
        lineage = run["lineage"]
        if set(lineage) != set(ORDER):
            raise ValueError("Unexpected lineage nodes")
        for index, step in enumerate(ORDER):
            expected = {"tool": STEP_TOOLS[step], "asset_name": None, "cache_key": None,
                        "depends_on": ORDER[:index], "upstream_cache_keys": [None] * index}
            if lineage[step] != expected:
                raise ValueError("Wrong lineage")
        results = run["results"]
        if set(results) != set(ORDER):
            raise ValueError("Wrong result nodes")
        stat = results["samples"]
        if set(stat) != {"count", "min", "max", "mean", "median", "variance", "std_dev"}:
            raise ValueError("Wrong stats fields")
        if type(stat["count"]) is not int or stat["count"] != len(values):
            raise ValueError("Wrong sample count")
        if not all(_finite_number(v) for k, v in stat.items() if k != "count"):
            raise ValueError("Non-finite stats")
        # Sanity check the bounds; IX, not Python, computes the actual statistics.
        if (stat["min"] != min(values) or stat["max"] != max(values)
                or not stat["min"] - 1e-6 <= stat["mean"] <= stat["max"] + 1e-6
                or not stat["min"] <= stat["median"] <= stat["max"]
                or stat["variance"] < 0 or stat["std_dev"] < 0):
            raise ValueError("Inconsistent stats")
        spread = results["spread"]
        if set(spread) != {"distance", "metric"} or spread["metric"] != "euclidean" or not _finite_number(spread["distance"]) or spread["distance"] < 0:
            raise ValueError("Wrong spread result")
        return results
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise IxBridgeError(f"Execution receipt refused: {exc}") from exc


def stats_pipeline(samples_json):
    """Execute exactly one fixed DAG through real IX catalog -> validate -> run."""
    values = _parse_samples(samples_json)
    spec = _fixed_spec(values)
    started = time.monotonic()
    deadline = started + BUDGET_S
    binary_sha = bridge.installed_hash()
    if not re.fullmatch("[0-9a-f]{64}", binary_sha):
        raise IxBridgeError("Invalid installed binary digest")
    catalog = _check_catalog(_rpc("ix_node_catalog", {}, binary_sha, deadline))
    validation = _rpc("ix_pipeline_validate", spec, binary_sha, deadline)
    _check_validation(validation)
    # Only reaches execution after exact shape and admission. No generic run access.
    run = _rpc("ix_pipeline_run", spec, binary_sha, deadline)
    results = _check_result(run, values)
    if time.monotonic() > deadline:
        raise IxBridgeError("Total pipeline budget expired; no receipt emitted")
    receipt = {"schema": "ix-comfyui-pipeline/v1", "pipeline_id": PIPELINE_ID,
               "ix_mcp_sha256": binary_sha, "spec_sha256": fingerprint(spec),
               "selected_catalog_sha256": fingerprint(catalog), "validation_sha256": fingerprint(validation),
               "run_sha256": fingerprint(run), "spec": spec, "catalog": catalog,
               "validation": validation, "run": run,
               "runtime_ms": round((time.monotonic() - started) * 1000)}
    return results, receipt
