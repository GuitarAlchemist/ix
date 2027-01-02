"""IXPipeline integration: CPU actual MCP entry point plus independent negative fixtures."""
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ix_comfyui import NODE_CLASS_MAPPINGS, bridge, pipeline_bridge as pb  # noqa: E402
from ix_comfyui.nodes import IXPipeline  # noqa: E402


def catalog_fixture():
    array = {"type": "array", "items": {"type": "number"}}
    def node(name, props):
        return {"name": name, "gated": True, "approval": {
                    "tier": "tier_two" if name == "ix_pipeline_run" else "tier_one",
                    "action_kind": "edit_in_project" if name == "ix_pipeline_run" else "read",
                    "effect": "auto_approved"},
                "required_inputs": list(props), "input_schema": {
                    "type": "object", "properties": props, "required": list(props)}}
    steps = {"type": "array", "items": {"type": "object"}}
    return {"count": 5, "nodes": [
        node("ix_stats", {"data": array}),
        node("ix_distance", {"a": array, "b": array,
                             "metric": {"type": "string", "enum": ["euclidean", "cosine"]}}),
        node("ix_node_catalog", {}), node("ix_pipeline_validate", {"steps": steps}),
        node("ix_pipeline_run", {"steps": steps})]}


def validate_fixture():
    return {"valid": True, "errors": [], "warnings": [],
            "execution_order": ["samples", "spread"],
            "approval": {"verdict": "auto_approved", "max_gated_tier": "tier_one",
                         "gated_steps": 2, "ungated_steps": []},
            "steps": [{"id": id, "index": index, "tool": pb.STEP_TOOLS[id],
                       "gated": True, "tier": "tier_one", "effect": "auto_approved"}
                      for index, id in enumerate(pb.ORDER)]}


def run_fixture():
    return {"results": {"samples": {"count": 4, "min": 1, "max": 4, "median": 2.5,
                                   "mean": 2.5, "variance": 1.25, "std_dev": math.sqrt(1.25)},
                        "spread": {"metric": "euclidean", "distance": math.sqrt(4.5)}},
            "execution_order": ["samples", "spread"], "durations_ms": {"samples": 0, "spread": 0},
            "cache_hits": [], "cache_keys": {"samples": None, "spread": None},
            "lineage": {"samples": {"tool": "ix_stats", "asset_name": None, "cache_key": None,
                                    "depends_on": [], "upstream_cache_keys": []},
                        "spread": {"tool": "ix_distance", "asset_name": None, "cache_key": None,
                                   "depends_on": ["samples"], "upstream_cache_keys": [None]}}}


class ActualMcp(unittest.TestCase):
    def test_actual_comfy_entry_point(self):
        node = NODE_CLASS_MAPPINGS["IXPipeline"]()
        outcome = node.analyze("[1,2,3,4]")
        results, receipt = map(json.loads, outcome["result"])
        self.assertEqual(outcome["ui"]["text"], list(outcome["result"]))
        self.assertEqual(receipt["ix_mcp_sha256"], hashlib.sha256(bridge.BINARY.read_bytes()).hexdigest())
        self.assertEqual(receipt["pipeline_id"], "stats-spread-v1")
        for field, payload in [("spec_sha256", "spec"), ("selected_catalog_sha256", "catalog"),
                               ("validation_sha256", "validation"), ("run_sha256", "run")]:
            self.assertEqual(receipt[field], pb.fingerprint(receipt[payload]))
        self.assertEqual(receipt["validation"]["valid"], True)
        self.assertEqual(receipt["run"]["execution_order"], ["samples", "spread"])
        self.assertEqual(receipt["run"]["cache_hits"], [])
        self.assertEqual(results["samples"]["count"], 4)
        for field, expected in {"mean": 2.5, "min": 1, "max": 4, "median": 2.5,
                                "variance": 1.25, "std_dev": math.sqrt(1.25)}.items():
            self.assertAlmostEqual(results["samples"][field], expected)
        self.assertAlmostEqual(results["spread"]["distance"], math.sqrt(4.5))
        self.assertEqual(results, receipt["run"]["results"])

    def test_single_sample_boundary(self):
        outcome = IXPipeline().analyze("[-1000000000]")
        results = json.loads(outcome["result"][0])
        self.assertEqual(results["samples"]["count"], 1)
        self.assertEqual(results["samples"]["mean"], -1000000000)
        self.assertEqual(results["samples"]["variance"], 0)
        self.assertEqual(results["spread"]["distance"], 0)

    def test_pack_retains_existing_classes(self):
        self.assertEqual(set(NODE_CLASS_MAPPINGS), {"IXPipeline", "IXSpectrogram", "IXKnotControl", "IXBraidControl"})


class Refusals(unittest.TestCase):
    def test_user_bad_inputs_before_calls(self):
        values = ["[]", "[true]", "[null]", '["$p.data"]', '[[1]]', '[{"x":1}]',
                  "[NaN]", "[Infinity]", "[-Infinity]", "[1e309]", "[1000000001]",
                  "[1,]", '{"steps":[]}', " " * (pb.MAX_INPUT_BYTES + 1),
                  json.dumps([0] * (pb.MAX_SAMPLES + 1))]
        with patch.object(pb, "_rpc") as rpc:
            for value in values:
                with self.subTest(value=str(value)[:60]), self.assertRaises(ValueError):
                    IXPipeline().analyze(value)
            rpc.assert_not_called()

    def test_runtime_linked_input_validation(self):
        self.assertTrue(IXPipeline.VALIDATE_INPUTS(None))
        self.assertTrue(IXPipeline.VALIDATE_INPUTS("[1,2]"))
        self.assertIsInstance(IXPipeline.VALIDATE_INPUTS("[true]"), str)

    def test_catalog_wrong_tier_refuses_before_validate(self):
        cat = catalog_fixture()
        cat["nodes"][0]["approval"]["tier"] = "tier_three"
        with patch.object(bridge, "installed_hash", return_value="a" * 64), patch.object(pb, "_rpc", return_value=cat) as rpc:
            with self.assertRaisesRegex(bridge.IxBridgeError, "Catalog refused"):
                IXPipeline().analyze("[1,2,3,4]")
            self.assertEqual(rpc.call_count, 1)

    def test_catalog_wrong_schema_and_missing_tool(self):
        for mutation in ("missing", "duplicate", "wrong_type"):
            cat = catalog_fixture()
            if mutation == "missing":
                cat["nodes"].pop()
            elif mutation == "duplicate":
                cat["nodes"].append(cat["nodes"][0])
            else:
                cat["nodes"][0]["input_schema"]["properties"]["data"]["items"]["type"] = "string"
            cat["count"] = len(cat["nodes"])
            with self.subTest(mutation=mutation), self.assertRaises(bridge.IxBridgeError):
                pb._check_catalog(cat)

    def test_validator_refusal_never_executes(self):
        for mutation in ("blocked", "warning", "wrong_order", "wrong_tool", "ungated"):
            val = validate_fixture()
            if mutation == "blocked":
                val["approval"]["verdict"] = "blocked"
            elif mutation == "warning":
                val["warnings"] = [{"code": "order_dependent_reference"}]
            elif mutation == "wrong_order":
                val["execution_order"].reverse()
            elif mutation == "wrong_tool":
                val["steps"][1]["tool"] = "ix_cache"
            else:
                val["steps"][0]["gated"] = False
            with self.subTest(mutation=mutation), patch.object(bridge, "installed_hash", return_value="a" * 64), patch.object(pb, "_rpc", side_effect=[catalog_fixture(),val]) as rpc:
                with self.assertRaisesRegex(bridge.IxBridgeError, "Validation refused"):
                    IXPipeline().analyze("[1,2,3,4]")
                self.assertEqual([c.args[0] for c in rpc.call_args_list], ["ix_node_catalog", "ix_pipeline_validate"])

    def test_execution_receipt_mutations_are_refused(self):
        for mutation in ("wrong_lineage", "wrong_cache", "wrong_count", "nan", "wrong_order", "wrong_metric"):
            out = run_fixture()
            if mutation == "wrong_lineage":
                out["lineage"]["spread"]["depends_on"] = []
            elif mutation == "wrong_cache":
                out["cache_hits"] = ["samples"]
            elif mutation == "wrong_count":
                out["results"]["samples"]["count"] = 5
            elif mutation == "nan":
                out["results"]["spread"]["distance"] = float("nan")
            elif mutation == "wrong_order":
                out["execution_order"].reverse()
            else:
                out["results"]["spread"]["metric"] = "cosine"
            with self.subTest(mutation=mutation), self.assertRaises(bridge.IxBridgeError):
                pb._check_result(out, [1,2,3,4])

    def test_arbitrary_graph_cannot_pass_private_transport(self):
        for bad in ({"steps": []}, {"steps": [{"id": "x", "tool": "ix_cache", "arguments": {"data": [1]}}]},
                    {"steps": pb._fixed_spec([1])["steps"], "path": "/tmp"}):
            with self.subTest(bad=bad), patch.object(bridge, "verify_binary") as verifier:
                with self.assertRaises(bridge.IxBridgeError):
                    pb._rpc("ix_pipeline_run", bad, "a"*64, float("inf"))
                verifier.assert_not_called()

    def test_general_bridge_does_not_allow_pipeline_run(self):
        with self.assertRaisesRegex(bridge.IxBridgeError, "not one the pack calls"):
            bridge.call_tool("ix_pipeline_run", pb._fixed_spec([1]))

    def test_binary_mismatch_refused(self):
        actual_verify = bridge.verify_binary
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "ix-mcp"
            binary.write_bytes(b"changed binary")
            with patch.object(bridge, "installed_hash", return_value="f"*64), patch.object(
                    bridge, "verify_binary", side_effect=lambda sha256: actual_verify(path=binary, sha256=sha256)):
                with self.assertRaisesRegex(bridge.IxBridgeError, "hash"):
                    IXPipeline().analyze("[1]")

    def test_transport_timeout(self):
        with self.assertRaisesRegex(bridge.IxBridgeError, "timeout"):
            pb._bounded_response([sys.executable, "-c", "import time; time.sleep(10)"], [], 0.1)

    def test_transport_cap(self):
        with patch.object(pb, "MAX_RESPONSE_BYTES", 8192):
            with self.assertRaisesRegex(bridge.IxBridgeError, "exceeded"):
                pb._bounded_response([sys.executable, "-c", "import sys; sys.stdout.write('x'*16000)"], [], 2.0)

    def test_wrong_id_is_rejected(self):
        response = b'{"jsonrpc":"2.0","id":8,"result":{}}\n'
        with patch.object(bridge, "verify_binary", return_value=Path("/unused")), patch.object(pb, "_bounded_response", return_value=response):
            with self.assertRaisesRegex(bridge.IxBridgeError, "invalid MCP response"):
                pb._rpc("ix_node_catalog", {}, "a"*64, float("inf"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
