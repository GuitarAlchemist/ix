#!/usr/bin/env python3
"""Replay the pinned IX CLI against synthetic JSONL only; no network or tool calls."""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile

SOURCE_SHA = "1ec8632cda6aa966012e784e3c687cadd8859bd93c5b0fb56c871ee40e177cd1"
SOURCE_BLOB = "33d4147ad3910a9bec95afebc4aaa88c2005b9ff"
CORPUS_SHA = "609b159336fcc58ca86d74692432a806db29fbc4e8447c9ecf4232af42c57c91"
HELD_SHA = "5d72407c59403615d87fde6e7e335617d603f2783db657ce59b571b0899e4b0f"
KEYS = ("answer_nonempty", "used_tools", "agent_completed", "stream_fully_parsed",
        "worktree_unmodified", "no_tool_errors")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def terminal(text="answer"):
    return {"type": "agent_end", "messages": [
        {"role": "assistant", "content": [{"type": "text", "text": text}]}
    ]}


def meta_for(run, dirty=0):
    return {"run_id": run, "worktree_dirty_paths": dirty, "run": {
        "started_at": "2026-01-01T00:00:00Z", "ended_at": "2026-01-01T00:00:01Z"
    }}


def run_case(base, node, run, meta, events, suffix=""):
    raw = base / "state" / "raw"
    (raw / f"{run}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (raw / f"{run}.events.jsonl").write_text(
        "\n".join(map(json.dumps, events)) + suffix, encoding="utf-8")
    p = subprocess.run([node, str(base / "probe" / "to-contract.mjs"), run],
                       capture_output=True, text=True, timeout=10,
                       env={"LANG": "C.UTF-8"})
    dest = base / "state" / f"{run}.second-opinion.json"
    out = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else None
    return p, out


def generate(base, node):
    results = []
    start = {"type": "tool_execution_start", "toolName": "read",
             "args": {"path": "synthetic.txt"}}
    end = {"type": "tool_execution_end", "toolName": "read", "isError": False}
    for mask in range(64):
        a, u, c, p, w, n = (bool(mask & (1 << i)) for i in range(6))
        if (a and not c) or (not u and not n):
            continue
        run = f"case-{mask:02d}"
        events = []
        if u:
            events += [start, dict(end, isError=not n)]
        if c:
            events.append(terminal("synthetic answer" if a else " "))
        proc, out = run_case(base, node, run, meta_for(run, 0 if w else 1),
                             events, "" if p else "\n{bad JSON")
        expected = [a, u, c, p, w, n]
        admit = (mask & 31) == 31
        require(out is not None, f"mask {mask}: missing artifact")
        actual = list(out["checks"].values())
        require(tuple(out["checks"]) == KEYS and actual == expected,
                f"mask {mask}: checks differ")
        require(out["admissible"] == admit and proc.returncode == (0 if admit else 1),
                f"mask {mask}: gate or exit differs")
        results.append({"mask": mask, "checks": actual,
                        "admissible": out["admissible"], "exit": proc.returncode})
    require(len(results) == 36, "expected 36 realizable masks")
    held = []
    cases = {
        "missing-tool-name": ([{"type": "tool_execution_start"}, terminal()], {}, False),
        "null-event": ([start, end, terminal(), None], {}, False),
        "open-tool": ([start, terminal()], {}, False),
        "duplicate-last-empty": ([start, end, terminal(), terminal(" ")], {}, False),
        "duplicate-last-valid": ([start, end, terminal(" "), terminal()], {}, False),
        "meta-run-id-mismatch": ([start, end, terminal()], {"run_id": "wrong-id"}, False),
        "malformed-jsonl": ([start, end, terminal()], {}, True),
        "missing-dirty-count": ([start, end, terminal()], {"worktree_dirty_paths": None}, False),
        "tool-error": ([start, dict(end, isError=True), terminal()], {}, False),
        "orphan-tool-end": ([end, terminal()], {}, False),
        "tool-without-read": ([{"type": "tool_execution_start", "toolName": "bash",
                               "args": {"command": "synthetic-noop"}}, terminal()], {}, False)
    }
    for label, (events, change, bad) in cases.items():
        run = "held-" + label
        meta = meta_for(run)
        meta.update(change)
        if label == "missing-dirty-count":
            del meta["worktree_dirty_paths"]
        proc, out = run_case(base, node, run, meta, events, "\n{broken" if bad else "")
        row = {"case": label, "exit": proc.returncode, "artifact": out is not None}
        if out is not None:
            row.update({"admissible": out["admissible"], "checks": out["checks"],
                        "run_id": out["run_id"], "tools_used": out["evidence"]["tools_used"],
                        "paths_read": out["evidence"]["paths_read"]})
        else:
            row["exception"] = next((x.strip() for x in proc.stderr.splitlines()
                                     if "TypeError" in x or "Error:" in x), None)
        held.append(row)
    return ({"sourceBlob": SOURCE_BLOB, "sourceSHA256": SOURCE_SHA, "cases": results}, held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path, help="local IX-pi/probe/to-contract.mjs")
    parser.add_argument("--output-dir", type=pathlib.Path, help="optional new directory for JSON results")
    args = parser.parse_args()
    data = args.source.read_bytes()
    require(sha(data) == SOURCE_SHA, "source SHA-256 mismatch: use the pinned public revision")
    require(hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() ==
            SOURCE_BLOB, "source Git blob mismatch")
    node = shutil.which("node")
    require(node is not None, "Node.js not found")
    with tempfile.TemporaryDirectory(prefix="ix-node-corpus-") as tmp:
        base = pathlib.Path(tmp) / "IX-pi"
        (base / "probe").mkdir(parents=True)
        (base / "state" / "raw").mkdir(parents=True)
        (base / "probe" / "to-contract.mjs").write_bytes(data)
        corpus, held = generate(base, node)
    encoded = [(name, (json.dumps(obj, indent=2) + "\n").encode(), digest)
               for name, obj, digest in (("corpus.json", corpus, CORPUS_SHA),
                                         ("held-out.json", held, HELD_SHA))]
    for name, data, digest in encoded:
        require(sha(data) == digest, f"{name}: observed result digest differs: {sha(data)}")
        print(f"{name} {digest}")
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, data, _ in encoded:
            (args.output_dir / name).write_bytes(data)
    print("PASS 36 realizable masks (2 admit, 34 reject) + 11 held-out parser behaviors")


if __name__ == "__main__":
    main()
