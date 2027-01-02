use ix_comfy_graph_contract::importer as r03;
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
fn load_raw(root: &Path, rel: &str, pin: &str) -> R<Vec<u8>> {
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
    Ok(b)
}
fn arr(v: &Value) -> R<&Vec<Value>> {
    v.as_array().ok_or_else(|| err("expected array"))
}
fn exact(v: &Value, keys: &[&str]) -> R<()> {
    let x = m(v)?;
    if x.len() != keys.len() || x.keys().any(|k| !keys.contains(&k.as_str())) {
        return Err(err("unexpected object fields"));
    }
    Ok(())
}
fn only(v: &Value, keys: &[&str]) -> R<()> {
    if m(v)?.keys().any(|k| !keys.contains(&k.as_str())) {
        return Err(err("unknown field"));
    }
    Ok(())
}
fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut a = Map::new();
            let mut keys: Vec<_> = m.keys().collect();
            keys.sort();
            for k in keys {
                a.insert(k.clone(), sorted(&m[k]));
            }
            Value::Object(a)
        }
        Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
        _ => v.clone(),
    }
}
fn canon(v: &Value) -> String {
    h(&serde_json::to_vec(&sorted(v)).unwrap())
}
fn unmeasured() -> Value {
    json!({"status":"unmeasured","duration_ms":null,"source":null})
}
fn port(name: &str, t: Value, status: &str) -> Value {
    json!({"name":name,"type":t,"status":status})
}
fn edge(a: &str, p: Value, b: &str, q: Value, k: &str, x: Value, y: Value, v: &str) -> Value {
    json!({"from_node":a,"from_port":p,"to_node":b,"to_port":q,"kind":k,"source_type":x,"target_type":y,"validation":v})
}
fn levels(nodes: &[Value], edges: &[Value]) -> R<Value> {
    let mut d = ix_pipeline::dag::Dag::<()>::new();
    let mut ids = BTreeSet::new();
    for n in nodes {
        let id = st(n, "id")?;
        if !nid(id) || !ids.insert(id) {
            return Err(err("invalid/duplicate node ID"));
        }
        d.add_node(id, ()).map_err(|e| err(e.to_string()))?;
    }
    let mut pairs = BTreeSet::new();
    for e in edges {
        let a = st(e, "from_node")?;
        let b = st(e, "to_node")?;
        if pairs.insert((a, b)) {
            d.add_edge(a, b).map_err(|e| err(e.to_string()))?;
        }
    }
    let layers: Vec<Vec<String>> = d
        .parallel_levels()
        .iter()
        .map(|l| {
            let mut v: Vec<_> = l.iter().map(|x| (*x).clone()).collect();
            v.sort();
            v
        })
        .collect();
    let order: Vec<_> = layers.iter().flatten().cloned().collect();
    if order.len() != nodes.len() {
        return Err(err("cycle or missing node"));
    }
    Ok(json!({"levels":layers,"topological_order":order}))
}
fn recognized_type(x: &Value) -> bool {
    x.is_null() || x.as_str().is_some_and(name)
}
fn ir(
    origin: &str,
    source: &str,
    catalog: &str,
    witness: Value,
    mut nodes: Vec<Value>,
    mut edges: Vec<Value>,
    provenance: Value,
) -> R<Value> {
    if !digest(source)
        || !digest(catalog)
        || nodes.is_empty()
        || nodes.len() > MAX_NODES
        || edges.len() > 8192
    {
        return Err(err("IR source/catalog or bounds"));
    }
    nodes.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    // Canonical lexical order: source ID/port, target ID/port, edge kind.
    edges.sort_by_key(|e| {
        format!(
            "{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}",
            e["from_node"].as_str().unwrap_or(""),
            e["from_port"].as_str().unwrap_or(""),
            e["to_node"].as_str().unwrap_or(""),
            e["to_port"].as_str().unwrap_or(""),
            e["kind"].as_str().unwrap_or("")
        )
    });
    let top = levels(&nodes, &edges)?;
    Ok(
        json!({"schema":"ix.graph.ir.v1","origin":origin,"source_sha256":source,"catalog_sha256":catalog,"import_witness_sha256":witness,"ix_source":IX,"nodes":nodes,"edges":edges,"topological_order":top["topological_order"],"levels":top["levels"],"provenance":provenance,"execution_authorized":false}),
    )
}
fn raw_bind(manifest: &Value, graph: &Value, catalog: &Value, cat_pin: &str) -> R<()> {
    let g = r03::graph(graph)?;
    let c = r03::catalog(catalog, cat_pin)?;
    let observed = r03::inspect(&g, &c)?;
    let mut declared = manifest["nodes"].clone();
    for n in declared
        .as_array_mut()
        .ok_or_else(|| err("invalid node array"))?
    {
        n["measurement"] = unmeasured();
    }
    if observed["nodes"] != declared
        || observed["edges"] != manifest["edges"]
        || c["source"] != manifest["catalog"]["source"]
        || c["completeness"] != manifest["catalog"]["completeness"]
    {
        return Err(err(
            "raw-vetted R03 graph disagrees with normalized manifest",
        ));
    }
    Ok(())
}
fn comfy(v: &Value, pin: &str, source: &str, catalog: &str) -> R<Value> {
    if v["schema"] != "ix.comfy.graph-manifest.v3"
        || v["mode"] != "analysis-only"
        || v["execution_authorized"] != false
        || v["ix_source"] != IX
        || v["workflow_sha256"] != source
        || v["catalog"]["sha256"] != catalog
        || !digest(source)
        || !digest(catalog)
    {
        return Err(err("Comfy manifest source/catalog/authorization binding"));
    }
    if v["native_ix"]["runtime"] != "ix-pipeline native Rust"
        || v["native_ix"]["nodes_executed"] != 9
        || v["native_ix"]["cache_hits"] != 0
    {
        return Err(err("unexpected R03 IX evidence"));
    }
    let supplied = arr(&v["nodes"])?;
    if supplied.is_empty() || supplied.len() > MAX_NODES {
        return Err(err("node cap"));
    }
    let mut nodes = vec![];
    let mut edges = vec![];
    let mut by = BTreeMap::new();
    let mut partial = false;
    let completeness = st(&v["catalog"], "completeness")?;
    if !["output-types-only", "input-output-schema"].contains(&completeness) {
        return Err(err("catalog completeness unknown"));
    }
    for n in supplied {
        let id = st(n, "id")?;
        let class = st(n, "class_type")?;
        if !nid(id) || !name(class) || by.insert(id, n).is_some() {
            return Err(err("invalid/duplicate Comfy node"));
        }
        let mut inputs = vec![];
        let mut outputs = vec![];
        let mut inames = BTreeSet::new();
        let mut status = true;
        if arr(&n["inputs"])?.len() > 128 || arr(&n["output_types"])?.len() > 128 {
            return Err(err("port cap"));
        }
        for p in arr(&n["inputs"])? {
            let k = st(p, "name")?;
            let val = st(p, "validation")?;
            if !name(k)
                || !inames.insert(k)
                || !["link", "literal"].contains(&st(p, "kind")?)
                || ![
                    "verified",
                    "unverified-target-port",
                    "unverified-polymorphic",
                ]
                .contains(&val)
                || !recognized_type(&p["expected_type"])
            {
                return Err(err("invalid Comfy port"));
            }
            if val == "verified"
                && (p["expected_type"].is_null() || completeness == "output-types-only")
            {
                return Err(err("verified port without full type coverage"));
            }
            if val == "unverified-target-port" && !p["expected_type"].is_null() {
                return Err(err("unknown target type contradiction"));
            }
            status &= val == "verified";
            inputs.push(port(k, p["expected_type"].clone(), val));
        }
        for (i, t) in arr(&n["output_types"])?.iter().enumerate() {
            if !t.as_str().is_some_and(name) {
                return Err(err("invalid Comfy output type"));
            }
            outputs.push(port(&i.to_string(), t.clone(), "verified"));
        }
        let verified = status && completeness == "input-output-schema";
        if n["ports_status"] != if verified { "verified" } else { "partial" } {
            return Err(err("node coverage mismatch"));
        }
        partial |= !verified;
        let (effect, basis) = match class {
            "SaveVideo" | "SaveImage" => (
                "external-declared",
                "declared output-writing class; no execution permission",
            ),
            "IXPipeline" => (
                "external-declared",
                "declared external IX bridge invocation; no execution permission",
            ),
            _ => (
                "unknown",
                "Comfy catalog has no independently certified effect contract",
            ),
        };
        let tm = &n["measurement"];
        exact(tm, &["status", "duration_ms", "source"])?;
        let tms = st(tm, "status")?;
        if tms == "unmeasured" {
            if !tm["duration_ms"].is_null() || !tm["source"].is_null() {
                return Err(err("unmeasured duration contradiction"));
            }
        } else if tms == "measured" {
            if tm["duration_ms"].as_u64().is_none()
                || tm["source"] != "caller-pinned-local-instrumentation"
            {
                return Err(err("untrusted measurement shape"));
            }
        } else {
            return Err(err("unknown measurement status"));
        }
        nodes.push(json!({"id":id,"kind":class,"backend":"comfy","effect":effect,"effect_basis":basis,"inputs":inputs,"outputs":outputs,"measurement":tm}));
    }
    let mut seen = BTreeSet::new();
    for e in arr(&v["edges"])? {
        let a = st(e, "from_node")?;
        let b = st(e, "to_node")?;
        let q = st(e, "to_port")?;
        let s = e["from_slot"]
            .as_u64()
            .filter(|n| *n < 128)
            .ok_or_else(|| err("invalid Comfy slot"))?;
        let an = by.get(a).ok_or_else(|| err("absent edge source"))?;
        let bn = by.get(b).ok_or_else(|| err("absent edge destination"))?;
        if !seen.insert((b, q)) {
            return Err(err("multiple links to same input"));
        }
        let typ = arr(&an["output_types"])?
            .get(s as usize)
            .ok_or_else(|| err("missing source slot"))?;
        let t = arr(&bn["inputs"])?
            .iter()
            .find(|x| x["name"] == q)
            .ok_or_else(|| err("missing target port"))?;
        if t["kind"] != "link"
            || typ != &e["source_type"]
            || t["expected_type"] != e["target_type"]
            || t["validation"] != e["validation"]
        {
            return Err(err("Comfy edge/port mismatch"));
        }
        let val = st(e, "validation")?;
        if val == "verified" && e["source_type"] != e["target_type"] {
            return Err(err("typed edge mismatch"));
        }
        if val == "unverified-polymorphic" {
            let a = st(e, "source_type")?;
            let b = st(e, "target_type")?;
            if !(a == "*" || b == "*" || a.contains(',') || b.contains(',')) {
                return Err(err("false polymorphism claim"));
            }
        }
        edges.push(edge(
            a,
            json!(s.to_string()),
            b,
            json!(q),
            "data",
            e["source_type"].clone(),
            e["target_type"].clone(),
            val,
        ));
    }
    for (id, n) in by {
        for p in arr(&n["inputs"])? {
            if (p["kind"] == "link") != seen.contains(&(id, st(p, "name")?)) {
                return Err(err("link/edge completeness mismatch"));
            }
        }
    }
    let top = levels(&nodes, &edges)?;
    if top["levels"] != v["levels"] || top["topological_order"] != v["topological_order"] {
        return Err(err("Comfy topology witness disagrees"));
    }
    if partial != (v["provenance"]["status"] == "partial") {
        return Err(err("Comfy provenance partial mismatch"));
    }
    let p = json!({"status":"partial","source":"r03-analysis-manifest","catalog_coverage":completeness,"importer_provenance":v["provenance"]["status"],"notes":["Structural coverage only; caller-pinned catalog and timing claims are not authenticated. Effects and origin runtime are not execution authorization."]});
    ir("comfy-api", source, catalog, json!(pin), nodes, edges, p)
}
fn yaml_guard(raw: &[u8]) -> R<String> {
    if raw.len() > 262144 {
        return Err(err("YAML cap"));
    }
    let t = std::str::from_utf8(raw).map_err(|_| err("non UTF-8 YAML"))?;
    if t.lines().count() > 4096 {
        return Err(err("YAML line cap"));
    }
    let mut flow = 0i32;
    for line in t.lines() {
        if line.len() > 8192
            || line.bytes().take_while(|x| *x == b' ').count() > 64
            || line.contains('\t')
            || line.chars().any(|c| c.is_control())
        {
            return Err(err("YAML line/indent/control cap"));
        }
        let trim = line.trim_start();
        if trim.starts_with('%')
            || trim == "---"
            || trim == "..."
            || trim.starts_with("--- ")
            || trim.starts_with("... ")
        {
            return Err(err("YAML directives/documents unsupported"));
        }
        let mut quote = '\0';
        let mut escape = false;
        let mut prev = ' ';
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            let before = prev;
            prev = c;
            if quote != '\0' {
                if quote == '"' && escape {
                    escape = false;
                    continue;
                }
                if quote == '"' && c == '\\' {
                    escape = true;
                    continue;
                }
                if c == quote {
                    if quote == '\'' && chars.peek() == Some(&'\'') {
                        chars.next();
                        continue;
                    }
                    quote = '\0';
                }
                continue;
            }
            if c == '#' && (before.is_whitespace() || matches!(before, '[' | '{' | ',')) {
                break;
            }
            if c == '"' || c == '\'' {
                quote = c;
                continue;
            }
            if matches!(c, '&' | '*' | '!' | '|' | '>' | '<') {
                return Err(err(
                    "YAML tags/anchors/aliases/merge/block scalar unsupported",
                ));
            }
            if matches!(c, '[' | '{') {
                flow += 1;
                if flow > 32 {
                    return Err(err("YAML flow depth cap"));
                }
            } else if matches!(c, ']' | '}') {
                flow -= 1;
                if flow < 0 {
                    return Err(err("YAML flow mismatch"));
                }
            }
        }
        if quote != '\0' {
            return Err(err("YAML multiline/unclosed quote unsupported"));
        }
    }
    if flow != 0 {
        return Err(err("YAML flow mismatch"));
    }
    Ok(t.into())
}
fn json_depth(v: &Value, d: usize, count: &mut usize) -> R<()> {
    *count += 1;
    if d > 32 || *count > 20000 {
        return Err(err("YAML expanded depth/value cap"));
    }
    match v {
        Value::Array(a) => {
            for x in a {
                json_depth(x, d + 1, count)?
            }
        }
        Value::Object(a) => {
            for (k, x) in a {
                if !name(k) {
                    return Err(err("YAML key bound"));
                }
                json_depth(x, d + 1, count)?
            }
        }
        Value::String(s) if s.len() > 32768 => return Err(err("YAML scalar cap")),
        _ => {}
    }
    Ok(())
}
fn ytrue(t: &str) -> bool {
    nid(t) && !t.contains('.') && !t.contains(':')
}
fn schema_type(s: &Value) -> Value {
    if let Some(t) = s["type"].as_str() {
        if t == "array" {
            let it = schema_type(&s["items"]);
            return json!(format!("array<{}>", it.as_str().unwrap_or("unknown")));
        }
        if ["string", "number", "integer", "boolean", "object", "null"].contains(&t) {
            return json!(t);
        }
    }
    Value::Null
}
fn schema_child(v: &Value, k: &str) -> Value {
    v["properties"].get(k).cloned().unwrap_or(Value::Null)
}
fn schema_path(mut v: Value, path: &[&str]) -> Value {
    for p in path {
        v = schema_child(&v, p)
    }
    v
}
fn compatible(a: &Value, b: &Value) -> bool {
    a == b || a == "integer" && b == "number" || a == "array<integer>" && b == "array<number>"
}
fn literal(v: &Value, s: &Value) -> R<bool> {
    let t = schema_type(s);
    if t.is_null() {
        return Ok(false);
    }
    let ty = s["type"].as_str().unwrap();
    let ok = match ty {
        "string" => v.is_string(),
        "number" => v.is_number(),
        "integer" => v.is_i64() || v.is_u64(),
        "boolean" => v.is_boolean(),
        "object" => v.is_object(),
        "array" => v.is_array(),
        "null" => v.is_null(),
        _ => false,
    };
    if !ok {
        return Err(err(format!("IX literal type mismatch expected {ty}")));
    }
    if let Some(a) = s["enum"].as_array() {
        if !a.contains(v) {
            return Err(err("IX enum mismatch"));
        }
    }
    if let Some(n) = v.as_f64() {
        if s["minimum"].as_f64().is_some_and(|m| n < m)
            || s["maximum"].as_f64().is_some_and(|m| n > m)
        {
            return Err(err("IX literal range mismatch"));
        }
    }
    if let Some(a) = v.as_array() {
        if s["minItems"].as_u64().is_some_and(|m| (a.len() as u64) < m)
            || s["maxItems"].as_u64().is_some_and(|m| (a.len() as u64) > m)
        {
            return Err(err("IX array bounds"));
        }
        let mut yes = true;
        for x in a {
            yes &= literal(x, &s["items"])?
        }
        return Ok(yes);
    }
    if let Some(a) = v.as_object() {
        let mut yes = true;
        if let Some(r) = s["required"].as_array() {
            for k in r {
                if !a.contains_key(k.as_str().ok_or_else(|| err("invalid required schema"))?) {
                    return Err(err("IX required property absent"));
                }
            }
        }
        for (k, x) in a {
            let child = schema_child(s, k);
            if child.is_null() && s["additionalProperties"] == false {
                return Err(err("IX unknown property"));
            }
            yes &= literal(x, &child)?;
        }
        return Ok(yes);
    }
    Ok(true)
}
fn walk_arg(
    v: &Value,
    s: &Value,
    path: &str,
    id: &str,
    spec: &ix_pipeline::spec::PipelineSpec,
    cat: &Value,
    edges: &mut Vec<Value>,
) -> R<bool> {
    if let Some(o) = v.as_object() {
        if o.len() == 1 && o.contains_key("from") {
            let r = o["from"]
                .as_str()
                .ok_or_else(|| err("malformed from-ref"))?;
            let seg: Vec<_> = r.split('.').collect();
            let src = seg[0];
            if !ytrue(src)
                || seg.iter().any(|x| !ytrue(x))
                || seg.len() > 16
                || !spec.stages.contains_key(src)
            {
                return Err(err("invalid from-ref"));
            }
            let src_skill = &spec.stages[src].skill;
            let out_schema = &cat[src_skill]["output_schema"];
            let src_schema = schema_path(out_schema.clone(), &seg[1..]);
            let a = schema_type(&src_schema);
            let b = schema_type(s);
            let valid = if a.is_null() || b.is_null() {
                false
            } else if !compatible(&a, &b) {
                return Err(err("IX reference type mismatch"));
            } else {
                true
            };
            edges.push(edge(
                src,
                json!(if seg.len() == 1 {
                    "$"
                } else {
                    &r[src.len() + 1..]
                }),
                id,
                json!(path),
                "data",
                a,
                b,
                if valid {
                    "verified"
                } else {
                    "unverified-schema"
                },
            ));
            return Ok(valid);
        }
        if o.len() == 1 && o.contains_key("param") {
            let k = o["param"]
                .as_str()
                .filter(|k| ytrue(k))
                .ok_or_else(|| err("malformed param-ref"))?;
            let d = spec.params.get(k).ok_or_else(|| err("unknown param-ref"))?;
            return if d.is_null() {
                Ok(false)
            } else {
                literal(d, s)
            };
        }
        if s["type"] != "object" && !s.is_null() {
            return Err(err("IX object input type mismatch"));
        }
        let mut yes = !s.is_null();
        if let Some(r) = s["required"].as_array() {
            for k in r {
                if !o.contains_key(k.as_str().ok_or_else(|| err("invalid required schema"))?) {
                    return Err(err("IX missing required input"));
                }
            }
        }
        for (k, x) in o {
            let child = schema_child(s, k);
            if child.is_null() && s["additionalProperties"] == false {
                return Err(err("IX unknown input port"));
            }
            yes &= walk_arg(x, &child, &format!("{path}.{k}"), id, spec, cat, edges)?;
        }
        return Ok(yes);
    }
    if let Some(a) = v.as_array() {
        if s["type"] != "array" && !s.is_null() {
            return Err(err("IX array input type mismatch"));
        }
        let mut yes = !s.is_null();
        if s["minItems"].as_u64().is_some_and(|m| (a.len() as u64) < m)
            || s["maxItems"].as_u64().is_some_and(|m| (a.len() as u64) > m)
        {
            return Err(err("IX array bounds"));
        }
        for (i, x) in a.iter().enumerate() {
            yes &= walk_arg(x, &s["items"], &format!("{path}.{i}"), id, spec, cat, edges)?
        }
        return Ok(yes);
    }
    literal(v, s)
}
fn yaml(raw: &[u8], pin: &str, catalog_only: bool) -> R<Value> {
    // Native actual crate linked; do not call any skills.
    let _ = std::hint::black_box(
        ix_agent::registered::batch1::stats as fn(Value) -> Result<Value, String>,
    );
    let t = yaml_guard(raw)?;
    let y: serde_yaml::Value = serde_yaml::from_str(&t).map_err(|e| err(e.to_string()))?;
    let rawv = serde_json::to_value(y).map_err(|e| err(e.to_string()))?;
    json_depth(&rawv, 0, &mut 0)?;
    only(&rawv, &["version", "params", "stages"])?;
    if let Some(v) = rawv.get("version") {
        if v != "1" {
            return Err(err("IX YAML version must be string 1"));
        }
    }
    let stages = m(&rawv["stages"])?;
    if stages.is_empty() || stages.len() > MAX_NODES {
        return Err(err("IX stage count"));
    }
    for (id, n) in stages {
        if !ytrue(id) {
            return Err(err("unsafe IX stage ID"));
        }
        only(n, &["skill", "args", "deps", "cache"])?;
        if let Some(x) = n.get("args") {
            m(x)?;
        }
        if let Some(x) = n.get("deps") {
            let mut seen = BTreeSet::new();
            for d in arr(x)? {
                let d = d
                    .as_str()
                    .filter(|s| ytrue(s))
                    .ok_or_else(|| err("malformed IX deps"))?;
                if !seen.insert(d) {
                    return Err(err("duplicate IX explicit dep"));
                }
            }
        }
    }
    let spec =
        ix_pipeline::spec::PipelineSpec::from_yaml_str(&t).map_err(|e| err(e.to_string()))?;
    let dag = ix_pipeline::lower::lower(&spec).map_err(|e| err(format!("native IX lower: {e}")))?;
    let mut cat = Map::new();
    for s in spec.stages.values() {
        let d =
            ix_registry::by_name(&s.skill).ok_or_else(|| err("unknown actual registered skill"))?;
        cat.insert(s.skill.clone(),json!({"name":d.name,"domain":d.domain,"crate":d.crate_name,"tags":d.governance_tags,"input_schema":(d.json_schema)(),"output_schema":(d.output_schema)()}));
    }
    let catalog = Value::Object(cat);
    let cat_sha = canon(&catalog);
    if catalog_only {
        return Ok(
            json!({"schema":"ix.graph.registry-catalog.v1","catalog_sha256":cat_sha,"descriptors":catalog}),
        );
    }
    let mut ns = vec![];
    let mut es = vec![];
    let mut partial = false;
    for (id, s) in &spec.stages {
        let d = &catalog[&s.skill];
        let sch = &d["input_schema"];
        let arg = m(&s.args)?;
        let mut ins = vec![];
        let mut outs = vec![];
        if let Some(req) = sch["required"].as_array() {
            for x in req {
                if !arg.contains_key(
                    x.as_str()
                        .ok_or_else(|| err("bad native required schema"))?,
                ) {
                    return Err(err("IX missing required input"));
                }
            }
        }
        for (k, v) in arg {
            let field = schema_child(sch, k);
            if field.is_null() && sch["properties"].is_object() {
                return Err(err("IX undeclared top-level input"));
            }
            let yes = walk_arg(v, &field, k, id, &spec, &catalog, &mut es)?;
            partial |= !yes;
            ins.push(port(
                k,
                schema_type(&field),
                if yes { "verified" } else { "unverified-schema" },
            ));
        }
        let out = &d["output_schema"];
        let ot = schema_type(out);
        outs.push(port(
            "$",
            ot.clone(),
            if ot.is_null() {
                "unverified-schema"
            } else {
                "verified"
            },
        ));
        if ot.is_null() {
            partial = true
        }
        if let Some(props) = out["properties"].as_object() {
            for (k, v) in props {
                let t = schema_type(v);
                partial |= t.is_null();
                outs.push(port(
                    k,
                    t.clone(),
                    if t.is_null() {
                        "unverified-schema"
                    } else {
                        "verified"
                    },
                ));
            }
        }
        for dep in &s.deps {
            es.push(edge(
                dep,
                Value::Null,
                id,
                Value::Null,
                "control",
                Value::Null,
                Value::Null,
                "declared",
            ));
        }
        let tags = arr(&d["tags"])?;
        let known_compute = ["stats", "distance", "fft", "number_theory"]
            .contains(&s.skill.as_str())
            && tags.iter().any(|x| x == "deterministic");
        let effect = if known_compute {
            "compute"
        } else if s.skill == "governance.check" {
            "external-declared"
        } else {
            "unknown"
        };
        let basis = if known_compute {
            "reviewed bounded IX skill classification from pinned source/registry; not execution authorization"
        } else if s.skill == "governance.check" {
            "pinned handler reads local constitution file; no execution authorization"
        } else {
            "registered IX skill but no reviewed effect classification"
        };
        ns.push(json!({"id":id,"kind":s.skill,"backend":"ix","effect":effect,"effect_basis":basis,"inputs":ins,"outputs":outs,"measurement":unmeasured()}));
    }
    // Expose precisely referenced nested endpoints, including undeclared output fields.
    for e in &es {
        if e["kind"] != "data" {
            continue;
        }
        for (node_key, port_key, ty_key, group) in [
            ("from_node", "from_port", "source_type", "outputs"),
            ("to_node", "to_port", "target_type", "inputs"),
        ] {
            let id = st(e, node_key)?;
            let endpoint = st(e, port_key)?;
            let typ = &e[ty_key];
            let n = ns
                .iter_mut()
                .find(|n| n["id"] == id)
                .ok_or_else(|| err("IX endpoint node missing"))?;
            let ports = n[group]
                .as_array_mut()
                .ok_or_else(|| err("IX endpoint ports missing"))?;
            if let Some(p) = ports.iter().find(|p| p["name"] == endpoint) {
                if p["type"] != *typ {
                    return Err(err("IX endpoint schema contradiction"));
                }
            } else {
                ports.push(port(
                    endpoint,
                    typ.clone(),
                    if typ.is_null() {
                        "unverified-schema"
                    } else {
                        "verified"
                    },
                ));
            }
        }
    }
    for n in &mut ns {
        for group in ["inputs", "outputs"] {
            n[group]
                .as_array_mut()
                .unwrap()
                .sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        }
    }
    let top = levels(&ns, &es)?;
    let native: Vec<Vec<String>> = dag
        .parallel_levels()
        .iter()
        .map(|l| {
            let mut v: Vec<_> = l.iter().map(|x| (*x).clone()).collect();
            v.sort();
            v
        })
        .collect();
    if json!(native) != top["levels"] {
        return Err(err("native IX lower topology mismatch"));
    }
    let provenance = json!({"status":if partial{"partial"}else{"verified"},"source":"native-ix-pipeline-spec-and-lower","catalog_coverage":"actual-linked-selected-descriptors","registry_selected_skills":catalog.as_object().unwrap().keys().collect::<Vec<_>>(),"native_lower_valid":true,"notes":["Actual registry, native parse/lower. Undeclared output schemas or unresolved parameters stay partial; no skill invocation."]});
    ir("ix-yaml", pin, &cat_sha, Value::Null, ns, es, provenance)
}
fn run(a: &[String], audit: bool) -> R<Value> {
    if a.len() != 4 && a.len() != 8 {
        return Err(err("usage: ix-yaml|ix-catalog ROOT FILE SHA | comfy ROOT MANIFEST SHA SOURCE_SHA CATALOG_SHA RAW_GRAPH RAW_CATALOG"));
    }
    let kind = a[0].clone();
    if ((kind == "ix-yaml" || kind == "ix-catalog") && a.len() != 4)
        || (kind == "comfy" && a.len() != 8)
        || !["ix-yaml", "ix-catalog", "comfy"].contains(&kind.as_str())
    {
        return Err(err("unknown import mode"));
    }
    let root = rootdir(Path::new(&a[1]))?;
    let raw = load_raw(&root, &a[2], &a[3])?;
    let pin = a[3].clone();
    let source = a.get(4).cloned().unwrap_or_default();
    let cat = a.get(5).cloned().unwrap_or_default();
    let raw_pair = if kind == "comfy" && a.len() == 8 {
        Some((
            load_raw(&root, &a[6], &source)?,
            load_raw(&root, &a[7], &cat)?,
        ))
    } else {
        None
    };

    // The only DAG executed contains analysis, not imported nodes. Native YAML lower
    // constructs an unevaluated DAG from the official registry and is never executed.
    let dag = PipelineBuilder::new()
        .source("pin", move || Ok(json!({"bytes":raw})))
        .node("normalize", |b| {
            b.input("pin", "pin").no_cache().compute(move |i| {
                let bytes: Vec<u8> = serde_json::from_value(i["pin"]["bytes"].clone())
                    .map_err(|e| err(e.to_string()))?;
                if kind == "ix-yaml" || kind == "ix-catalog" {
                    yaml(&bytes, &pin, kind == "ix-catalog")
                } else {
                    let manifest = parse(&bytes)?;
                    if let Some((g, c)) = &raw_pair {
                        raw_bind(&manifest, &parse(g)?, &parse(c)?, &cat)?;
                    }
                    comfy(&manifest, &pin, &source, &cat)
                }
            })
        })
        .node("canonical", |b| {
            b.input("ir", "normalize").no_cache().compute(|i| {
                let mut r = i["ir"].clone();
                r["canonical_sha256"] = json!(canon(&r));
                Ok(r)
            })
        })
        .build()
        .map_err(|e| err(e.to_string()))?;
    let r = execute(&dag, &HashMap::new(), &NoCache)?;
    let result = r
        .output("canonical")
        .ok_or_else(|| err("IR missing"))?
        .clone();
    if audit {
        return Ok(
            json!({"schema":"ix.graph.analysis-receipt.v1","native_ix":{"runtime":"ix-pipeline native Rust","nodes_executed":r.node_results.len(),"cache_hits":r.cache_hits,"levels":r.execution_order},"imported_nodes_executed":0,"execution_authorized":false,"result":result}),
        );
    }
    Ok(result)
}
fn main() {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let audit = a.first().is_some_and(|x| x == "--audit");
    match run(if audit { &a[1..] } else { &a }, audit) {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap()),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1)
        }
    }
}
