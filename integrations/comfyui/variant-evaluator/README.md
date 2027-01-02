# Experimental compare-only variant evaluator

This isolated Node 24+ TypeScript module evaluates a narrowly bounded agent **proposal**, not an execution request. It accepts exact caller-pinned bytes for policy, proposal, baseline/candidate raw Comfy API workflows, normalized `ix.graph.ir.v1` projections, baseline/candidate receipt declarations, and optional same-case quality declarations. No external provider dependencies, network, model, subprocess, code execution from proposal data, file writes, auto-apply or promotion. The CLI reads only explicitly named regular local files (2 MiB cap, symlinks refused); every digest is supplied separately from the document. Test fixtures are synthetic, not observed runs.

The first supported parameter is one bounded integer `<node>.inputs.steps` change. Policy specifies exact from/to and per-run comparison budgets; proposal can only tighten them. Baseline and candidate workflows must differ exactly at that path. Graphs bind to the workflow digest/canonical IR hash, and the evaluator checks nodes, typed ports, link edges, DAG and topology; partial type coverage, partial provenance or changed catalogs hold. Comparable proof declarations require identical case/environment hashes, distinct artifact hashes, known metrics and a quality declaration bound to both artifacts. Negative, missing, incomparable, failed or pending evidence does not produce a fabricated score. Actual resource admission and execution are expressly outside this module.

- `REJECTED`: malformed, contradictory or disallowed input.
- `HOLD`: absent/pending/failed candidate, unknown required metric, unverified types/provenance, catalog change, compare budget exceeded, unmeasured or regressed quality.
- `SYNTHETIC_REVIEW_CANDIDATE`: synthetic success only.
- `CALLER_ATTESTED_REVIEW_CANDIDATE`: syntactically valid externally supplied declarations eligible for human review only. A caller-provided hash proves byte equality, **not** signer identity, independent raw evidence validation, actual execution or measurement truth. This module does not issue an execution/admission token; all outputs set execution_authorized=false, apply_authorized=false, promotion=HOLD and automatic_actions=[].

Quality scores are caller declarations (normalized 0..1, higher better, same-case and artifact-bound); no objective image/video metric is implemented. All timing/resource limits are illustrative policy data, not platform-specific GPU limits or admission floors. The external effect gate remains separate.

## Reproduce using only synthetic fixtures

From this directory (Node 24 or newer, no installation required):

    node test.mjs
    node cli.test.mjs

The CLI test actually invokes the command with exact separate fixture digests; complete, pending, corrupt-hash and unknown-argument controls are covered. To prepare inspectable fixture files:

    node fixtures/synthetic.mjs new-synthetic-directory

This writes synthetic JSON plus `hashes.json` in a new destination; provide each digest separately to `node src/cli.ts`:

    --policy FILE --policy-sha SHA
    --proposal FILE --proposal-sha SHA
    --baselineWorkflow FILE --baselineWorkflow-sha SHA
    --candidateWorkflow FILE --candidateWorkflow-sha SHA
    --baselineIR FILE --baselineIR-sha SHA
    --candidateIR FILE --candidateIR-sha SHA
    --baselineReceipt FILE --baselineReceipt-sha SHA
    [--candidateReceipt FILE --candidateReceipt-sha SHA]
    [--quality FILE --quality-sha SHA]

Output is JSON on stdout; rejected inputs exit 2. Other outcomes exit 0 and require inspecting verdict. The module never writes output itself. Tests use only synthetic inputs and temporary directories which are removed.

The normalized receipt and quality schemas are an experimental comparison boundary, not a generalized Comfy execution receipt standard. The workflow shape and IR are deliberately narrow (Comfy API numeric/link fields; no GUI-format conversion). All example identifiers and values are invented for this fixture.
