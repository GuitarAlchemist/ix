//! R02 read-only CPU receipt coupon. Never contacts a ComfyUI server or spawns a model.
use super::*;
fn exact_graph() -> Value {
    json!({"1":{"class_type":"IXPipeline","inputs":{"samples_json":"[1,2,3,4]"}}})
}
fn uuid(v: &str) -> bool {
    v.len() == 36
        && v.bytes().enumerate().all(|(i, b)| {
            if [8, 13, 18, 23].contains(&i) {
                b == b'-'
            } else {
                b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
            }
        })
        && v != "00000000-0000-0000-0000-000000000000"
}
fn verify_catalog(c: &Value) -> R<Value> {
    let j = &c["IXPipeline"];
    let required = &j["input"]["required"];
    if obj(c)?.len() != 1
        || obj(required)?.len() != 1
        || required["samples_json"] != json!(["STRING",{"default":"[1, 2, 3, 4]","multiline":true}])
        || j["input"]["optional"]
            .as_object()
            .is_some_and(|o| !o.is_empty())
        || j["output"] != json!(["STRING", "STRING"])
        || j["output_name"] != json!(["results_json", "receipt_json"])
        || j["output_node"] != true
        || j["category"] != "IX/analysis"
    {
        return Err(e("IXPipeline real catalog contract mismatch"));
    }
    Ok(
        json!({"class":"IXPipeline","input":"samples_json:STRING","outputs":["results_json:STRING","receipt_json:STRING"],"output_node":true}),
    )
}
fn verify_stats(st: &Value) -> R<()> {
    let sys = &st["system"];
    if sys["comfyui_version"].as_str().is_none() || !s(sys, "pytorch_version")?.ends_with("+cpu") {
        return Err(e("ComfyUI CPU metadata mismatch"));
    }
    let devices = st["devices"]
        .as_array()
        .ok_or_else(|| e("devices absent"))?;
    if devices.len() != 1 || devices[0]["type"] != "cpu" {
        return Err(e("non-CPU or extra device refused"));
    }
    let argv = sys["argv"]
        .as_array()
        .ok_or_else(|| e("server argv absent"))?;
    let args: Vec<_> = argv
        .iter()
        .map(|x| x.as_str().ok_or_else(|| e("non-string argv")))
        .collect::<R<_>>()?;
    if !args.contains(&"--cpu")
        || !args.windows(2).any(|w| w == ["--listen", "127.0.0.1"])
        || !args
            .windows(2)
            .any(|w| w[0] == "--port" && w[1].parse::<u16>().is_ok_and(|p| p >= 1024))
        || !args.contains(&"--disable-all-custom-nodes")
        || !args
            .windows(2)
            .any(|w| w[0] == "--whitelist-custom-nodes" && w[1] == "ix_comfyui")
        || (!args.contains(&"--disable-api-nodes")
            && !args.contains(&"--disable-partner-nodes")
            && !args.contains(&"--offline"))
    {
        return Err(e("CPU isolation argv refused"));
    }
    if args.iter().any(|a| {
        matches!(
            *a,
            "--cuda-device"
                | "--default-device"
                | "--directml"
                | "--gpu-only"
                | "--highvram"
                | "--lowvram"
                | "--novram"
                | "--listen-all"
        )
    }) {
        return Err(e("GPU/device override refused"));
    }
    Ok(())
}
fn canon(v: &Value) -> R<Vec<u8>> {
    serde_json::to_vec(v).map_err(|x| e(x.to_string()))
}
fn timeline(j: &Value, pid: &str) -> R<Value> {
    let m = j["status"]["messages"]
        .as_array()
        .ok_or_else(|| e("Comfy execution timeline missing"))?;
    let mut start = None;
    let mut end = None;
    let mut cache = false;
    let mut last = 0u64;
    for item in m {
        let a = item.as_array().ok_or_else(|| e("bad timeline event"))?;
        if a.len() != 2 {
            return Err(e("bad timeline event shape"));
        }
        let name = a[0].as_str().ok_or_else(|| e("bad event name"))?;
        let b = &a[1];
        if b["prompt_id"] != pid {
            return Err(e("timeline prompt mismatch"));
        }
        let ts = u(b, "timestamp")?;
        if ts < last {
            return Err(e("timeline nonmonotonic"));
        }
        last = ts;
        match name {
            "execution_start" if start.is_none() => start = Some(ts),
            "execution_success" if end.is_none() => end = Some(ts),
            "execution_cached" if !cache && b["nodes"] == json!([]) => cache = true,
            _ => return Err(e("unexpected/duplicate execution event or cache hit")),
        }
    }
    let (a, b) = (
        start.ok_or_else(|| e("execution_start absent"))?,
        end.ok_or_else(|| e("execution_success absent"))?,
    );
    if !cache || b < a {
        return Err(e("timeline incomplete"));
    }
    Ok(
        json!({"start_timestamp_ms":a,"success_timestamp_ms":b,"execution_ms":b-a,"cache_hits":[],"events":3}),
    )
}
fn bind_live_history(h: &Value, graph: &Value, pid: &str, client: &str) -> R<Value> {
    let j = checked_history(h, graph, pid, client)?;
    if j["prompt"][4] != json!(["1"])
        || obj(&j["outputs"])?.len() != 1
        || obj(&j["outputs"]["1"])?.keys().any(|x| x != "text")
    {
        return Err(e("unexpected real history output shape"));
    }
    let text = j["outputs"]["1"]["text"]
        .as_array()
        .ok_or_else(|| e("missing terminal text"))?;
    if text.len() != 2
        || text
            .iter()
            .any(|v| !v.is_string() || v.as_str().unwrap().len() > JSON_CAP / 2)
    {
        return Err(e("expected exactly two bounded STRING outputs"));
    }
    timeline(&j, pid)?;
    Ok(j)
}
fn closef(v: f64, w: f64) -> bool {
    (v - w).abs() <= 1e-12
}
fn verify_ix_outputs(
    j: &Value,
    mcp_sha: &str,
    catalog_sha: &str,
    validation_sha: &str,
) -> R<Value> {
    let text = j["outputs"]["1"]["text"]
        .as_array()
        .ok_or_else(|| e("terminal absent"))?;
    let result_bytes = text[0]
        .as_str()
        .ok_or_else(|| e("result string"))?
        .as_bytes();
    let receipt_bytes = text[1]
        .as_str()
        .ok_or_else(|| e("receipt string"))?
        .as_bytes();
    let results = parse(result_bytes)?;
    let receipt = parse(receipt_bytes)?;
    if canon(&results)? != result_bytes || canon(&receipt)? != receipt_bytes {
        return Err(e("noncanonical or duplicate JSON in node outputs"));
    }
    if receipt["schema"] != "ix-comfyui-pipeline/v1"
        || receipt["pipeline_id"] != "stats-spread-v1"
        || receipt["ix_mcp_sha256"] != mcp_sha
    {
        return Err(e("IX receipt identity"));
    }
    let exp_spec = json!({"steps":[{"arguments":{"data":[1,2,3,4]},"id":"samples","tool":"ix_stats"},{"arguments":{"a":["$samples.min","$samples.max"],"b":["$samples.mean","$samples.mean"],"metric":"euclidean"},"depends_on":["samples"],"id":"spread","tool":"ix_distance"}]});
    if receipt["spec"] != exp_spec {
        return Err(e("IX spec linkage"));
    }
    for (field, digest_key, pin) in [
        ("spec", "spec_sha256", ""),
        ("catalog", "selected_catalog_sha256", catalog_sha),
        ("validation", "validation_sha256", validation_sha),
        ("run", "run_sha256", ""),
    ] {
        let got = hash(&canon(&receipt[field])?);
        if s(&receipt, digest_key)? != got || (!pin.is_empty() && got != pin) {
            return Err(e(format!("IX {field} digest mismatch")));
        }
    }
    let run = &receipt["run"];
    if run["execution_order"] != json!(["samples", "spread"])
        || run["cache_hits"] != json!([])
        || run["cache_keys"] != json!({"samples":null,"spread":null})
        || run["lineage"]["samples"]["tool"] != "ix_stats"
        || run["lineage"]["samples"]["depends_on"] != json!([])
        || run["lineage"]["spread"]["tool"] != "ix_distance"
        || run["lineage"]["spread"]["depends_on"] != json!(["samples"])
        || run["results"] != results
        || u(&receipt, "runtime_ms")? > 30000
    {
        return Err(e("IX run lineage/results/budget mismatch"));
    }
    let data = [1., 2., 3., 4.];
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let var = data.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / data.len() as f64;
    let dist = ((data[0] - mean).powi(2) + (data[3] - mean).powi(2)).sqrt();
    let n = &results["samples"];
    if obj(&results)?.len() != 2
        || obj(n)?.len() != 7
        || u(n, "count")? != 4
        || !closef(num(n, "mean")?, mean)
        || !closef(num(n, "median")?, mean)
        || !closef(num(n, "variance")?, var)
        || !closef(num(n, "std_dev")?, var.sqrt())
        || num(n, "min")? != data[0]
        || num(n, "max")? != data[3]
        || obj(&results["spread"])?.len() != 2
        || results["spread"]["metric"] != "euclidean"
        || !closef(num(&results["spread"], "distance")?, dist)
    {
        return Err(e("independent numeric oracle failed"));
    }

    Ok(
        json!({"results":results,"results_sha256":hash(result_bytes),"artifact":{"kind":"ix-receipt-json","filename":"ix-node-receipt.json","sha256":hash(receipt_bytes),"bytes":receipt_bytes.len()},"oracle":{"status":"PASS","sample_count":4,"mean":mean,"variance":var,"std_dev":var.sqrt(),"spread":dist},"ix_run_sha256":receipt["run_sha256"],"ix_spec_sha256":receipt["spec_sha256"]}),
    )
}
fn pinned(path: &str, digest: &str) -> R<Value> {
    let b = bytes(Path::new(path), JSON_CAP)?;
    if hash(&b) != digest {
        return Err(e("CPU input byte pin mismatch"));
    }
    parse(&b)
}
pub fn run(a: &[String]) -> R<()> {
    if a.len() != 13 {
        return Err(e("usage cpu-replay WORKFLOW SHA CATALOG SHA STATS SHA HISTORY SHA MCP_SHA IX_CATALOG_SHA IX_VALIDATION_SHA PROMPT_UUID CLIENT_UUID"));
    }
    if !uuid(&a[11])
        || !uuid(&a[12])
        || a[11] == a[12]
        || a.iter()
            .enumerate()
            .filter(|(i, _)| [1, 3, 5, 7, 8, 9, 10].contains(i))
            .any(|(_, x)| !digest(x))
    {
        return Err(e("CPU receipt scope/pin refusal"));
    }
    let graph = pinned(&a[0], &a[1])?;
    if graph != exact_graph() {
        return Err(e("fixed stats coupon graph required"));
    }
    let catalog = pinned(&a[2], &a[3])?;
    let stats = pinned(&a[4], &a[5])?;
    let hist = pinned(&a[6], &a[7])?;
    let pid = a[11].clone();
    let client = a[12].clone();
    let mcp = a[8].clone();
    let ic = a[9].clone();
    let iv = a[10].clone();
    let wfsha = a[1].clone();
    let csha = a[3].clone();
    let hsha = a[7].clone();
    let ssha = a[5].clone();
    let dag=PipelineBuilder::new().source("workflow_pin",move||Ok(graph.clone()))
 .node("validate_catalog",|b|b.input("graph","workflow_pin").no_cache().compute(move|_|verify_catalog(&catalog)))
 .node("cpu_metadata",|b|b.input("catalog","validate_catalog").no_cache().compute(move|_|{verify_stats(&stats)?;Ok(json!({"cpu_only_claim":true}))}))
 .node("history_binding",|b|b.input("graph","workflow_pin").input("metadata","cpu_metadata").no_cache().compute(move|i|bind_live_history(&hist,&i["graph"],&pid,&client)))
 .node("artifact_verification",|b|b.input("history","history_binding").no_cache().compute(move|i|verify_ix_outputs(&i["history"],&mcp,&ic,&iv)))
 .node("receipt",|b|b.input("history","history_binding").input("artifact","artifact_verification").no_cache().compute(move|i|{let prompt=i["history"]["prompt"][1].as_str().ok_or_else(||e("history prompt"))?;Ok(json!({"schema":"ix.comfy.cpu-replay.v2","mode":"recorded-read-only","workflow_sha256":wfsha,"catalog_sha256":csha,"history_sha256":hsha,"stats_sha256":ssha,"execution_timeline":timeline(&i["history"],prompt)?,"artifact":i["artifact"],"execution_authorized":false,"promotion":"HOLD","source_authentication":"caller-pinned-only"}))})).build().map_err(|x|e(x.to_string()))?;
    print_result(&dag)
}
