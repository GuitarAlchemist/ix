use ix_pipeline::{
    builder::PipelineBuilder,
    executor::{execute, NoCache, PipelineError},
};
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt, fs,
    io::Read,
    path::{Component, Path, PathBuf},
};

const IX: &str = "b5ecdae90b0c6450d8514486cd7147c37f672462";
const CAP: usize = 4 * 1024 * 1024;
const MAX_NODES: usize = 256;
type R<T> = Result<T, PipelineError>;
fn err(s: impl Into<String>) -> PipelineError {
    PipelineError::ComputeError(s.into())
}
fn h(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}
fn name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.chars().all(|c| !c.is_control())
}
fn nid(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-.:".contains(&c))
}
fn m(v: &Value) -> R<&Map<String, Value>> {
    v.as_object().ok_or_else(|| err("expected JSON object"))
}
fn st<'a>(v: &'a Value, k: &str) -> R<&'a str> {
    v[k].as_str()
        .ok_or_else(|| err(format!("missing string {k}")))
}

struct Strict(Value);
impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Strict;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                write!(f, "JSON without duplicate keys")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Strict, E> {
                Ok(Strict(json!(v)))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Strict, E> {
                Ok(Strict(json!(v)))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Strict, E> {
                Ok(Strict(json!(v)))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Strict, E> {
                if !v.is_finite() {
                    return Err(E::custom("nonfinite"));
                }
                Ok(Strict(json!(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Strict, E> {
                Ok(Strict(json!(v)))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Strict, E> {
                Ok(Strict(json!(v)))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Strict, E> {
                Ok(Strict(Value::Null))
            }
            fn visit_none<E: de::Error>(self) -> Result<Strict, E> {
                Ok(Strict(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Strict, A::Error> {
                let mut v = vec![];
                while let Some(x) = a.next_element::<Strict>()? {
                    v.push(x.0);
                }
                Ok(Strict(json!(v)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Strict, A::Error> {
                let mut v = Map::new();
                while let Some((k, x)) = a.next_entry::<String, Strict>()? {
                    if v.insert(k, x.0).is_some() {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                }
                Ok(Strict(Value::Object(v)))
            }
        }
        d.deserialize_any(V)
    }
}
fn parse(b: &[u8]) -> R<Value> {
    serde_json::from_slice::<Strict>(b)
        .map(|v| v.0)
        .map_err(|e| err(e.to_string()))
}
fn rootdir(p: &Path) -> R<PathBuf> {
    if !p.is_absolute() {
        return Err(err("absolute local input root required"));
    }
    let mut cur = PathBuf::from("/");
    for x in p.components() {
        match x {
            Component::RootDir => {}
            Component::Normal(v) => {
                cur.push(v);
                if !fs::symlink_metadata(&cur)
                    .map_err(|e| err(e.to_string()))?
                    .is_dir()
                {
                    return Err(err("root ancestor not directory or symlink"));
                }
            }
            _ => return Err(err("unsafe root component")),
        }
    }
    Ok(cur)
}
fn load(root: &Path, rel: &str, pin: &str) -> R<Value> {
    if !digest(pin)
        || rel.contains('\\')
        || rel.contains(':')
        || rel.starts_with('/')
        || rel
            .split('/')
            .any(|x| x.is_empty() || x == "." || x == "..")
    {
        return Err(err("unsafe local relative path or digest"));
    }
    let mut p = root.to_owned();
    let parts: Vec<_> = rel.split('/').collect();
    for (i, x) in parts.iter().enumerate() {
        p.push(x);
        let d = fs::symlink_metadata(&p).map_err(|e| err(e.to_string()))?;
        if (i + 1 == parts.len() && !d.is_file())
            || (i + 1 < parts.len() && !d.is_dir())
            || d.file_type().is_symlink()
        {
            return Err(err("symlink/nonregular input refused"));
        }
    }
    let f = fs::File::open(&p).map_err(|e| err(e.to_string()))?;
    let mut b = vec![];
    f.take(CAP as u64 + 1)
        .read_to_end(&mut b)
        .map_err(|e| err(e.to_string()))?;
    if b.len() > CAP || h(&b) != pin {
        return Err(err("input pin or size mismatch"));
    }
    parse(&b)
}
pub fn graph(v: &Value) -> R<Value> {
    let a = m(v)?;
    if a.contains_key("nodes") || a.contains_key("links") || a.contains_key("workflow") {
        return Err(err(
            "UI/export wrapper is not Comfy API JSON; export API prompt graph",
        ));
    }
    if a.is_empty() || a.len() > MAX_NODES {
        return Err(err("node cap (1..256)"));
    }
    for (id, n) in a {
        if !nid(id)
            || !name(st(n, "class_type")?)
            || m(n)?
                .keys()
                .any(|k| !["class_type", "inputs", "_meta"].contains(&k.as_str()))
        {
            return Err(err("unsupported API node"));
        }
        let i = m(&n["inputs"])?;
        if i.len() > 128 || i.keys().any(|k| !name(k)) {
            return Err(err("input cap/name"));
        }
    }
    Ok(v.clone())
}
fn outputs(v: &Value) -> R<Vec<String>> {
    let a = v
        .as_array()
        .ok_or_else(|| err("catalog output array missing"))?;
    if a.len() > 128 {
        return Err(err("output cap"));
    }
    a.iter()
        .map(|x| {
            x.as_str()
                .filter(|s| name(s))
                .map(str::to_owned)
                .ok_or_else(|| err("invalid output type"))
        })
        .collect()
}
pub fn catalog(v: &Value, _pin: &str) -> R<Value> {
    if v["schema"] == "ix.comfy.output-types-only.v1" {
        let a = v["classes"]
            .as_array()
            .ok_or_else(|| err("partial catalog classes missing"))?;
        if a.is_empty() || a.len() > MAX_NODES {
            return Err(err("partial catalog cap"));
        }
        let mut cls = Map::new();
        for row in a {
            let c = st(row, "class")?;
            let os = outputs(&row["outputs"])?;
            if m(row)?.len() != 2
                || !name(c)
                || cls.insert(c.into(), json!({"output":os})).is_some()
            {
                return Err(err("duplicate or invalid partial class"));
            }
        }
        return Ok(
            json!({"classes":cls,"source":"caller-pinned-output-summary","completeness":"output-types-only"}),
        );
    }
    let classes = m(v)?;
    if classes.is_empty() || classes.len() > 4096 {
        return Err(err("catalog class cap"));
    }
    for (c, def) in classes {
        if !name(c) {
            return Err(err("invalid catalog class"));
        }
        outputs(&def["output"])?;
        let input = m(&def["input"])?;
        for key in ["required", "optional"] {
            if let Some(group) = input.get(key) {
                let group = m(group)?;
                if group.len() > 128 {
                    return Err(err("catalog port cap"));
                }
                for (port, spec) in group {
                    if !name(port)
                        || !spec.as_array().is_some_and(|a| {
                            !a.is_empty() && a.len() <= 2 && (a[0].is_string() || a[0].is_array())
                        })
                    {
                        return Err(err("unsupported port schema"));
                    }
                }
            }
        }
    }
    Ok(
        json!({"classes":v,"source":"caller-pinned-local-object-info","completeness":"input-output-schema"}),
    )
}
fn link(v: &Value) -> R<Option<(&str, usize)>> {
    if let Some(a) = v.as_array() {
        if a.len() != 2 {
            return Err(err(
                "array input unsupported: expected two-element API link",
            ));
        }
        let id = a[0]
            .as_str()
            .filter(|s| nid(s))
            .ok_or_else(|| err("malformed source ID"))?;
        let slot = a[1]
            .as_u64()
            .filter(|n| *n < 128)
            .ok_or_else(|| err("malformed output slot"))?;
        return Ok(Some((id, slot as usize)));
    }
    Ok(None)
}
fn typ(v: &Value) -> Option<String> {
    if let Some(s) = v.as_str() {
        Some(s.into())
    } else if v.is_array() {
        Some("COMBO".into())
    } else {
        None
    }
}
fn link_type(source: &str, target: &Value) -> R<&'static str> {
    if target.is_array() {
        return Err(err(
            "COMBO target link not supported by conservative importer",
        ));
    }
    let x = target.as_str().ok_or_else(|| err("target type absent"))?;
    if source == "*" || x == "*" || source.contains(',') || x.contains(',') {
        return Ok("unverified-polymorphic");
    }
    if source != x {
        return Err(err(format!("link type mismatch {source}->{x}")));
    }
    Ok("verified")
}
fn dynamic_choice<'a>(spec: &'a Value, v: &Value) -> R<&'a Value> {
    let key = v
        .as_str()
        .ok_or_else(|| err("dynamic combo requires literal key"))?;
    let options = spec[1]["options"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 256)
        .ok_or_else(|| err("dynamic combo options absent"))?;
    let mut found = options.iter().filter(|x| x["key"] == key);
    let picked = found
        .next()
        .ok_or_else(|| err("invalid dynamic combo choice"))?;
    if found.next().is_some() {
        return Err(err("ambiguous dynamic option"));
    }
    Ok(picked)
}
fn expand_group(
    group: &Value,
    inputs: &Map<String, Value>,
    effective: &mut BTreeMap<String, Value>,
    depth: usize,
) -> R<()> {
    if depth > 8 {
        return Err(err("dynamic schema depth cap"));
    }
    for (k, required) in [("required", true), ("optional", false)] {
        if let Some(ports) = group.get(k) {
            for (port, spec) in m(ports)? {
                if !required && depth == 0 && spec[1]["hidden"] == true {
                    continue;
                }
                if required && !inputs.contains_key(port) {
                    return Err(err(format!("missing required port {port}")));
                }
                if effective.insert(port.clone(), spec.clone()).is_some() {
                    return Err(err("ambiguous effective input schema"));
                }
                if effective.len() > 128 {
                    return Err(err("effective input cap"));
                }
                if spec[0] == "COMFY_DYNAMICCOMBO_V3" {
                    if let Some(v) = inputs.get(port) {
                        let choice = dynamic_choice(spec, v)?;
                        expand_group(&choice["inputs"], inputs, effective, depth + 1)?;
                    }
                }
            }
        }
    }
    Ok(())
}
fn literal(v: &Value, spec: &Value) -> R<&'static str> {
    let t = &spec[0];
    if t.is_array() {
        if !t.as_array().unwrap().contains(v) {
            return Err(err("combo literal mismatch"));
        }
        return Ok("verified");
    }
    let x = t.as_str().ok_or_else(|| err("invalid port type"))?;
    if x == "COMFY_DYNAMICCOMBO_V3" {
        dynamic_choice(spec, v)?;
        return Ok("verified");
    }
    let good = match x {
        "STRING" => v.as_str().is_some_and(|s| s.len() <= 32768),
        "INT" => v.is_i64() || v.is_u64(),
        "FLOAT" => v.as_f64().is_some_and(f64::is_finite),
        "BOOLEAN" => v.is_boolean(),
        _ => return Err(err("opaque input cannot be literal")),
    };
    if !good {
        return Err(err("literal type mismatch"));
    }
    if let Some(n) = v.as_f64() {
        if spec[1]["min"].as_f64().is_some_and(|a| n < a)
            || spec[1]["max"].as_f64().is_some_and(|a| n > a)
        {
            return Err(err("literal numeric range"));
        }
    }
    Ok("verified")
}
pub fn inspect(g: &Value, c: &Value) -> R<Value> {
    let classes = &c["classes"];
    let partial = c["completeness"] == "output-types-only";
    let mut ns = vec![];
    let mut es = vec![];
    for (id, n) in m(g)? {
        let class = st(n, "class_type")?;
        let def = classes
            .get(class)
            .ok_or_else(|| err(format!("unknown catalog class {class}")))?;
        let out = outputs(&def["output"])?;
        let ins = m(&n["inputs"])?;
        let mut ports = vec![];
        let mut fully = !partial;
        let mut effective = BTreeMap::new();
        if !partial {
            expand_group(&def["input"], ins, &mut effective, 0)?;
        }
        for (port, v) in ins {
            let spec = if partial {
                None
            } else {
                Some(
                    effective
                        .get(port)
                        .ok_or_else(|| err(format!("unknown or inactive port {class}.{port}")))?,
                )
            };
            let expect = spec.and_then(|x| typ(&x[0]));
            if let Some((src, slot)) = link(v)? {
                let pn = g.get(src).ok_or_else(|| err("dangling link source"))?;
                let pc = st(pn, "class_type")?;
                let pd = classes.get(pc).ok_or_else(|| err("unknown source class"))?;
                let po = outputs(&pd["output"])?;
                let source = po
                    .get(slot)
                    .ok_or_else(|| err("source slot out of range"))?;
                let val = if let Some(t) = spec {
                    link_type(source, &t[0])?
                } else {
                    "unverified-target-port"
                };
                fully &= val == "verified";
                es.push(json!({"from_node":src,"from_slot":slot,"to_node":id,"to_port":port,"source_type":source,"target_type":expect,"validation":val}));
                ports.push(
                    json!({"name":port,"kind":"link","expected_type":expect,"validation":val}),
                );
            } else {
                if v.is_object() || v.is_null() || v.as_str().is_some_and(|s| s.len() > 32768) {
                    return Err(err("unsupported literal shape/cap"));
                }
                let val = if let Some(t) = spec {
                    literal(v, t)?
                } else {
                    "unverified-target-port"
                };
                fully &= val == "verified";
                ports.push(
                    json!({"name":port,"kind":"literal","expected_type":expect,"validation":val}),
                );
            }
        }
        ns.push(json!({"id":id,"class_type":class,"output_types":out,"ports_status":if fully{"verified"}else{"partial"},"inputs":ports,"measurement":{"status":"unmeasured","duration_ms":null,"source":null}}));
    }
    if es.len() > 8192 {
        return Err(err("edge cap"));
    }
    Ok(json!({"nodes":ns,"edges":es}))
}
fn topology(v: &Value) -> R<Value> {
    let ns = v["nodes"].as_array().unwrap();
    let es = v["edges"].as_array().unwrap();
    let mut inc: BTreeMap<String, usize> = ns
        .iter()
        .map(|n| (n["id"].as_str().unwrap().into(), 0))
        .collect();
    let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for e in es {
        let a = st(e, "from_node")?;
        let b = st(e, "to_node")?;
        *inc.get_mut(b).unwrap() += 1;
        adj.entry(a.into()).or_default().push(b.into());
    }
    let mut q: BTreeSet<String> = inc
        .iter()
        .filter(|(_, x)| **x == 0)
        .map(|(a, _)| a.clone())
        .collect();
    let mut order = vec![];
    let mut levels = vec![];
    while !q.is_empty() {
        let layer = std::mem::take(&mut q);
        for a in &layer {
            order.push(a.clone());
            if let Some(bs) = adj.get(a) {
                for b in bs {
                    let n = inc.get_mut(b).unwrap();
                    *n -= 1;
                    if *n == 0 {
                        q.insert(b.clone());
                    }
                }
            }
        }
        levels.push(layer.into_iter().collect::<Vec<_>>());
    }
    if order.len() != ns.len() {
        return Err(err("cyclic API graph"));
    }
    Ok(json!({"topological_order":order,"levels":levels}))
}
fn observation(v: &Value, pin: &str, wf: &str) -> R<Value> {
    if v.is_null() {
        return Ok(
            json!({"status":"unmeasured","workflow_execution_ms":null,"notes":[],"evidence_sha256":null}),
        );
    }
    if v["schema"] == "ix.comfy.workflow-span.v1" {
        if v["workflow_sha256"] != wf
            || v["source"] != "caller-pinned-local-instrumentation"
            || m(v)?.len() != 4
        {
            return Err(err("workflow span witness metadata"));
        }
        let t = v["workflow_execution_ms"]
            .as_u64()
            .filter(|n| *n <= 86_400_000)
            .ok_or_else(|| err("workflow span bound"))?;
        return Ok(
            json!({"status":"caller-pinned-workflow-span","workflow_execution_ms":t,"notes":["Caller-pinned whole-workflow interval; not authenticated and not stage timing."],"evidence_sha256":pin}),
        );
    }
    if v["schema"] == "ix.comfy.node-timing-trace.v1" {
        if v["workflow_sha256"] != wf
            || v["source"] != "caller-pinned-local-instrumentation"
            || m(v)?.len() != 4
        {
            return Err(err("timing witness metadata"));
        }
        let timings = m(&v["nodes"])?;
        if timings.is_empty() || timings.len() > MAX_NODES {
            return Err(err("timing node count"));
        }
        for (id, t) in timings {
            let start = t["started_ms"]
                .as_u64()
                .filter(|n| *n <= 9_007_199_254_740_991)
                .ok_or_else(|| err("timing start"))?;
            let finish = t["finished_ms"]
                .as_u64()
                .filter(|n| *n <= 9_007_199_254_740_991 && *n >= start && *n - start <= 86_400_000)
                .ok_or_else(|| err("timing finish"))?;
            if !nid(id) || m(t)?.len() != 2 || finish < start {
                return Err(err("timing schema"));
            }
        }
        return Ok(
            json!({"status":"caller-pinned-node-timing","workflow_execution_ms":null,"notes":["Caller-pinned timestamps; importer checks structure and graph consistency but does not authenticate instrumentation."],"timings":timings,"evidence_sha256":pin}),
        );
    }
    Err(err(
        "unsupported measurement witness; no arbitrary timing claims",
    ))
}
fn apply_timings(graph: &mut Value, topology: &Value, obs: &Value) -> R<Value> {
    let unmeasured = || json!({"status":"unmeasured","critical_path_ms":null,"critical_path":[],"reason":"No complete independently measured per-node durations; workflow span is not critical path."});
    if obs["status"] != "caller-pinned-node-timing" {
        return Ok(unmeasured());
    }
    let timings = m(&obs["timings"])?;
    let ids: BTreeSet<String> = graph["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["id"].as_str().unwrap().into())
        .collect();
    if timings.keys().any(|k| !ids.contains(k)) {
        return Err(err("timing node absent from graph"));
    }
    let dur = |t: &Value| t["finished_ms"].as_u64().unwrap() - t["started_ms"].as_u64().unwrap();
    for e in graph["edges"].as_array().unwrap() {
        let a = st(e, "from_node")?;
        let b = st(e, "to_node")?;
        if let (Some(x), Some(y)) = (timings.get(a), timings.get(b)) {
            if x["finished_ms"].as_u64().unwrap() > y["started_ms"].as_u64().unwrap() {
                return Err(err("timing dependency precedence violation"));
            }
        }
    }
    for n in graph["nodes"].as_array_mut().unwrap() {
        if let Some(t) = timings.get(st(n, "id")?) {
            n["measurement"] = json!({"status":"measured","duration_ms":dur(t),"source":"caller-pinned-local-instrumentation"});
        }
    }
    if timings.len() != ids.len() {
        return Ok(unmeasured());
    }
    let mut best: BTreeMap<String, (u64, Vec<String>)> = BTreeMap::new();
    for n in topology["topological_order"].as_array().unwrap() {
        let id = n.as_str().unwrap();
        let mut b = (0, Vec::<String>::new());
        for e in graph["edges"].as_array().unwrap() {
            if e["to_node"] == id {
                let parent = best.get(st(e, "from_node")?).unwrap();
                if parent.0 > b.0 || (parent.0 == b.0 && (b.1.is_empty() || parent.1 < b.1)) {
                    b = parent.clone()
                }
            }
        }
        b.0 += dur(&timings[id]);
        b.1.push(id.into());
        best.insert(id.into(), b);
    }
    let mut final_path = (0, Vec::<String>::new());
    for b in best.values() {
        if b.0 > final_path.0
            || (b.0 == final_path.0 && (final_path.1.is_empty() || b.1 < final_path.1))
        {
            final_path = b.clone();
        }
    }
    Ok(
        json!({"status":"measured","critical_path_ms":final_path.0,"critical_path":final_path.1,"reason":"Weighted DAG path over complete caller-pinned node spans; not authenticated and not end-to-end elapsed time."}),
    )
}
fn run(a: &[String]) -> R<Value> {
    if a.len() != 5 && a.len() != 7 {
        return Err(err(
            "usage ROOT WORKFLOW WORKFLOW_SHA CATALOG CATALOG_SHA [WITNESS WITNESS_SHA]",
        ));
    }
    let root = rootdir(Path::new(&a[0]))?;
    let g = load(&root, &a[1], &a[2])?;
    let c = load(&root, &a[3], &a[4])?;
    let (w, wp) = if a.len() == 7 {
        (load(&root, &a[5], &a[6])?, a[6].clone())
    } else {
        (Value::Null, String::new())
    };
    let cp = a[4].clone();
    let wp2 = wp.clone();
    let wf = a[2].clone();
    let cp2 = cp.clone();
    let wf2 = wf.clone();
    let dag=PipelineBuilder::new().source("workflow_pin",move||Ok(g.clone())).source("catalog_pin",move||Ok(c.clone())).source("measurement_pin",move||Ok(w.clone()))
 .node("validate_api",|b|b.input("workflow","workflow_pin").no_cache().compute(|i|graph(&i["workflow"])))
 .node("validate_catalog",|b|b.input("catalog","catalog_pin").no_cache().compute(move|i|catalog(&i["catalog"],&cp)))
 .node("inspect_ports_edges",|b|b.input("graph","validate_api").input("catalog","validate_catalog").no_cache().compute(|i|inspect(&i["graph"],&i["catalog"])))
 .node("topological_sort",|b|b.input("graph","inspect_ports_edges").no_cache().compute(|i|topology(&i["graph"])))
 .node("measurement_binding",|b|b.input("api","validate_api").input("measurement","measurement_pin").no_cache().compute(move|i|observation(&i["measurement"],&wp2,&wf)))
 .node("manifest",|b|b.input("graph","inspect_ports_edges").input("topology","topological_sort").input("catalog","validate_catalog").input("measurement","measurement_binding").no_cache().compute(move|i|{
 let c=&i["catalog"];let mut g=i["graph"].clone();let path_cost=apply_timings(&mut g,&i["topology"],&i["measurement"])?;let complete=g["nodes"].as_array().unwrap().iter().all(|n|n["ports_status"]=="verified");let mut notes=vec!["Exact input byte pins checked. Catalog trust still depends on independent acquisition. No node execution was attempted."];
 if !complete{notes.push("Target input signatures unavailable or polymorphic; type/port coverage is incomplete.")}
 Ok(json!({"schema":"ix.comfy.graph-manifest.v3","mode":"analysis-only","ix_source":IX,"workflow_sha256":wf2,"catalog":{"sha256":cp2,"source":c["source"],"completeness":c["completeness"]},"nodes":g["nodes"],"edges":g["edges"],"topological_order":i["topology"]["topological_order"],"levels":i["topology"]["levels"],"provenance":{"status":if !complete{"partial"}else{"caller-pinned-catalog"},"notes":notes},"cost":path_cost,"observations":i["measurement"],"execution_authorized":false}))
 })).build().map_err(|x|err(x.to_string()))?;
    let r = execute(&dag, &HashMap::new(), &NoCache)?;
    let mut v = r
        .output("manifest")
        .ok_or_else(|| err("manifest missing"))?
        .clone();
    v["native_ix"] = json!({"runtime":"ix-pipeline native Rust","nodes_executed":r.node_results.len(),"cache_hits":r.cache_hits,"levels":r.execution_order});
    Ok(v)
}
pub fn entrypoint() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap()),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1)
        }
    }
}
