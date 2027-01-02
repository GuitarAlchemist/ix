//! Experimental fixture adapter and read-only replay. No real dispatch.
#![allow(dead_code)]
#[cfg(feature = "fixture-http")]
use ix_pipeline::gate::StageGate;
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
use std::fmt;
#[cfg(feature = "fixture-http")]
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};
mod cpu_coupon;
const IX_SHA: &str = "b5ecdae90b0c6450d8514486cd7147c37f672462";
const CLASSES: [&str; 7] = [
    "FixtureModel",
    "FixtureText",
    "FixtureLatent",
    "FixtureSampler",
    "FixtureDecode",
    "FixtureVideo",
    "FixtureSave",
];
const JSON_CAP: usize = 2 * 1024 * 1024;
const VIDEO_CAP: u64 = 64 * 1024 * 1024;
type R<T> = Result<T, PipelineError>;
fn e(s: impl Into<String>) -> PipelineError {
    PipelineError::ComputeError(s.into())
}
fn io<T>(r: std::io::Result<T>) -> R<T> {
    r.map_err(|x| e(x.to_string()))
}
fn hash(x: &[u8]) -> String {
    format!("{:x}", Sha256::digest(x))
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
        .map_err(|x| e(x.to_string()))
}
fn bytes(p: &Path, cap: usize) -> R<Vec<u8>> {
    let m = io(fs::symlink_metadata(p))?;
    if !m.is_file() || m.len() > cap as u64 {
        return Err(e("missing, symlink, or oversized file"));
    }
    let mut b = vec![];
    io(io(File::open(p))?.take(cap as u64 + 1).read_to_end(&mut b))?;
    if b.len() > cap {
        return Err(e("file exceeds bound"));
    }
    Ok(b)
}
fn load(p: &Path) -> R<Value> {
    parse(&bytes(p, JSON_CAP)?)
}
fn write_new(p: &Path, v: &Value) -> R<()> {
    let b = serde_json::to_vec_pretty(v).map_err(|x| e(x.to_string()))?;
    let mut f = io(OpenOptions::new().write(true).create_new(true).open(p))?;
    io(f.write_all(&b))?;
    io(f.sync_all())?;
    #[cfg(unix)]
    {
        io(io(File::open(p.parent().ok_or_else(|| e("parent missing"))?))?.sync_all())?;
    }
    Ok(())
}
fn safe_id(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 100
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
fn safe_name(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 160
        && v != "."
        && v != ".."
        && !v.starts_with('.')
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}
fn obj(v: &Value) -> R<&serde_json::Map<String, Value>> {
    v.as_object().ok_or_else(|| e("expected object"))
}
fn s<'a>(v: &'a Value, k: &str) -> R<&'a str> {
    v[k].as_str()
        .ok_or_else(|| e(format!("missing string {k}")))
}
fn u(v: &Value, k: &str) -> R<u64> {
    v[k].as_u64()
        .ok_or_else(|| e(format!("missing integer {k}")))
}
fn num(v: &Value, k: &str) -> R<f64> {
    v[k].as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| e(format!("missing finite {k}")))
}
fn digest(v: &str) -> bool {
    v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit())
}
fn dir(p: &Path) -> R<PathBuf> {
    let m = io(fs::symlink_metadata(p))?;
    if !m.is_dir() {
        return Err(e("directory must exist and not be a symlink"));
    }
    io(fs::canonicalize(p))
}
fn workflow(p: &Path, expected: &str) -> R<Value> {
    let b = bytes(p, JSON_CAP)?;
    if !digest(expected) || !hash(&b).eq_ignore_ascii_case(expected) {
        return Err(e("workflow sha256 mismatch"));
    }
    let v = parse(&b)?;
    validate_graph(&v, None)?;
    Ok(v)
}
fn expected_output_types(class: &str) -> &'static [&'static str] {
    match class {
        "FixtureModel" => &["FIXTURE_MODEL"],
        "FixtureText" => &["FIXTURE_COND"],
        "FixtureLatent" => &["FIXTURE_LATENT"],
        "FixtureSampler" => &["FIXTURE_SAMPLES", "STRING"],
        "FixtureDecode" => &["IMAGE", "AUDIO", "FLOAT"],
        "FixtureVideo" => &["VIDEO"],
        "FixtureSave" => &["VIDEO"],
        _ => &[],
    }
}
fn dfs(id: &str, g: &Value, vis: &mut HashSet<String>, done: &mut HashSet<String>) -> R<()> {
    if done.contains(id) {
        return Ok(());
    }
    if !vis.insert(id.into()) {
        return Err(e("cycle"));
    }
    for v in obj(&g[id]["inputs"])?.values() {
        if let Some(a) = v.as_array() {
            if a.len() != 2 {
                return Err(e("invalid link shape"));
            }
            let pred = a[0].as_str().ok_or_else(|| e("bad source id"))?;
            let slot = a[1].as_u64().ok_or_else(|| e("bad output slot"))?;
            let node = g.get(pred).ok_or_else(|| e("missing source"))?;
            if slot as usize >= expected_output_types(s(node, "class_type")?).len() {
                return Err(e("output slot out of range"));
            }
            dfs(pred, g, vis, done)?
        }
    }
    vis.remove(id);
    done.insert(id.into());
    Ok(())
}
fn validate_graph(g: &Value, cat: Option<&Value>) -> R<Value> {
    let nodes = obj(g)?;
    if nodes.len() != 7 {
        return Err(e("exact seven-node synthetic video graph required"));
    }
    let mut seen = HashSet::new();
    let mut sink = String::new();
    let mut latent = None;
    let mut sampler = None;
    let mut fixture_model = None;
    for (id, node) in nodes {
        if !safe_id(id) || !id.bytes().all(|b| b.is_ascii_digit()) {
            return Err(e("unsupported node ID"));
        }
        let class = s(node, "class_type")?;
        if !CLASSES.contains(&class) || !seen.insert(class) {
            return Err(e("non-allowlisted or duplicate class"));
        }
        let ins = obj(&node["inputs"])?;
        if ins.len() > 64 {
            return Err(e("input cap"));
        }
        for (k, v) in ins {
            if !safe_id(k) || v.is_object() || v.is_null() {
                return Err(e("unsupported literal"));
            }
            if v.as_str().is_some_and(|x| x.len() > 8192) {
                return Err(e("string cap"));
            }
        }
        if class == "FixtureModel" {
            fixture_model = ins.get("model")
        }
        if class == "FixtureSave" {
            sink = id.clone()
        }
        if class == "FixtureLatent" {
            latent = Some(&node["inputs"])
        }
        if class == "FixtureSampler" {
            sampler = Some(&node["inputs"])
        }
        if let Some(cat) = cat {
            let c = &cat[class];
            let out = c["output"]
                .as_array()
                .ok_or_else(|| e("catalog class absent"))?;
            let exp = expected_output_types(class);
            if out.len() != exp.len() || out.iter().zip(exp).any(|(a, b)| a.as_str() != Some(*b)) {
                return Err(e("catalog output mismatch"));
            }
            let req = obj(&c["input"]["required"])?;
            let opt = c["input"]["optional"].as_object();
            for k in req.keys() {
                if !ins.contains_key(k) {
                    return Err(e(format!("missing required {class}.{k}")));
                }
            }
            for (k, v) in ins {
                let spec = req
                    .get(k)
                    .or_else(|| opt.and_then(|x| x.get(k)))
                    .ok_or_else(|| e(format!("unknown input {class}.{k}")))?;
                let t = &spec[0];
                if let Some(a) = v.as_array() {
                    if a.len() != 2 {
                        return Err(e("link shape"));
                    }
                    let pred = a[0].as_str().ok_or_else(|| e("bad source"))?;
                    let slot = a[1].as_u64().ok_or_else(|| e("bad slot"))? as usize;
                    let typ = expected_output_types(s(
                        g.get(pred).ok_or_else(|| e("missing predecessor"))?,
                        "class_type",
                    )?)
                    .get(slot)
                    .ok_or_else(|| e("slot range"))?;
                    if t.as_str() != Some(typ) {
                        return Err(e("link type mismatch"));
                    }
                } else if let Some(choices) = t.as_array() {
                    if !choices.contains(v) {
                        return Err(e("enum mismatch"));
                    }
                } else {
                    match t.as_str() {
                        Some("STRING") if v.is_string() => {}
                        Some("INT") if v.as_u64().is_some() || v.as_i64().is_some() => {}
                        Some("FLOAT") if v.as_f64().is_some_and(f64::is_finite) => {}
                        Some("BOOLEAN") if v.is_boolean() => {}
                        _ => return Err(e(format!("literal type mismatch {class}.{k}"))),
                    };
                    if let Some(x) = v.as_f64() {
                        if spec[1]["min"].as_f64().is_some_and(|m| x < m)
                            || spec[1]["max"].as_f64().is_some_and(|m| x > m)
                        {
                            return Err(e("numeric range"));
                        }
                    }
                }
            }
        }
    }
    let mut done = HashSet::new();
    dfs(&sink, g, &mut HashSet::new(), &mut done)?;
    if done.len() != nodes.len() {
        return Err(e("disconnected nodes"));
    }
    if fixture_model != Some(&json!("fixture-only")) {
        return Err(e("enum mismatch: synthetic fixture model required"));
    }
    let l = latent.ok_or_else(|| e("latent absent"))?;
    let a = sampler.ok_or_else(|| e("sampler absent"))?;
    let w = u(l, "width")?;
    let h = u(l, "height")?;
    let fps = num(l, "fps")?;
    let sec = num(l, "seconds")?;
    if !(16..=640).contains(&w)
        || !(16..=352).contains(&h)
        || fps != 12.5
        || sec != 2.
        || u(l, "batch_size")? != 1
        || u(a, "steps")? != 2
        || u(a, "seed")? != 42
    {
        return Err(e("fixture envelope exceeded"));
    }
    Ok(
        json!({"nodes":7,"sink":sink,"width":w,"height":h,"fps":fps,"duration_s":sec,"frames":25,"seed":42}),
    )
}
#[cfg(feature = "fixture-http")]
#[derive(Clone)]
struct Http {
    port: u16,
}
#[cfg(feature = "fixture-http")]
impl Http {
    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> R<Value> {
        let data = body
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|x| e(x.to_string()))?
            .unwrap_or_default();
        if data.len() > JSON_CAP {
            return Err(e("request cap"));
        }
        let allowed = matches!(
            (method, path),
            ("GET", "/api/object_info")
                | ("GET", "/api/object_info/IXPipeline")
                | ("GET", "/api/system_stats")
                | ("GET", "/api/queue")
                | ("GET", "/api/history")
                | ("POST", "/api/prompt")
        ) || method == "GET"
            && path.strip_prefix("/api/history/").is_some_and(safe_id);
        if !allowed {
            return Err(e("HTTP path refused"));
        }
        let mut stream = io(TcpStream::connect_timeout(
            &SocketAddr::from((Ipv4Addr::LOCALHOST, self.port)),
            Duration::from_secs(2),
        ))?;
        io(stream.set_write_timeout(Some(Duration::from_secs(3))))?;
        let head=format!("{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",self.port,data.len());
        io(stream.write_all(head.as_bytes()))?;
        io(stream.write_all(&data))?;
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut response = vec![];
        let mut buf = [0u8; 8192];
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(e("HTTP deadline"));
            }
            io(stream.set_read_timeout(Some(remaining)))?;
            let n = io(stream.read(&mut buf))?;
            if n == 0 {
                break;
            }
            response.extend_from_slice(&buf[..n]);
            if response.len() > JSON_CAP + 8192 {
                return Err(e("HTTP response cap"));
            }
        }
        let index = response
            .windows(4)
            .position(|x| x == b"\r\n\r\n")
            .ok_or_else(|| e("HTTP header missing"))?;
        if index > 8192 {
            return Err(e("header cap"));
        }
        let header = std::str::from_utf8(&response[..index]).map_err(|_| e("invalid header"))?;
        if !header
            .lines()
            .next()
            .is_some_and(|l| l.starts_with("HTTP/1.0 200 ") || l.starts_with("HTTP/1.1 200 "))
        {
            return Err(e("HTTP non-200 (no retry)"));
        }
        let mut content_length = None;
        for line in header.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                if k.eq_ignore_ascii_case("transfer-encoding") {
                    return Err(e("chunked transfer unsupported"));
                }
                if k.eq_ignore_ascii_case("content-length") {
                    if content_length.is_some() {
                        return Err(e("duplicate length"));
                    }
                    content_length =
                        Some(v.trim().parse::<usize>().map_err(|_| e("invalid length"))?)
                }
            }
        }
        let value = &response[index + 4..];
        if content_length != Some(value.len()) || value.len() > JSON_CAP {
            return Err(e("incomplete/oversized reply"));
        }
        parse(value)
    }
}
#[cfg(feature = "fixture-http")]
struct FixtureGate;
#[cfg(feature = "fixture-http")]
impl StageGate for FixtureGate {
    fn check(&self, stage_id: &str, skill: &str, a: &Value) -> Result<(), String> {
        if stage_id != "submit_or_reconcile"
            || skill != "ComfyWorkflow"
            || a["fixture"] != true
            || a["offline"] != true
            || a["queue_empty"] != true
            || a["vram_free_mib"].as_u64().unwrap_or(0) < 12000
            || a["ram_free_gib"].as_u64().unwrap_or(0) < 30
        {
            return Err("fixture/offline/resource/effect guard refused".into());
        }
        Ok(())
    }
}
#[cfg(feature = "fixture-http")]
fn prep_stats(h: &Http) -> R<Value> {
    let st = h.call("GET", "/api/system_stats", None)?;
    let q = h.call("GET", "/api/queue", None)?;
    let empt = q["queue_running"].as_array().is_some_and(Vec::is_empty)
        && q["queue_pending"].as_array().is_some_and(Vec::is_empty);
    Ok(
        json!({"fixture":st["system"]["fixture"],"offline":st["system"]["offline"],"queue_empty":empt,"vram_free_mib":u(&st["devices"][0],"vram_free")?/1048576,"ram_free_gib":u(&st["system"],"ram_free")?/1073741824}),
    )
}
fn bind_response(resp: &Value) -> R<String> {
    let id = s(resp, "prompt_id")?;
    if !safe_id(id)
        || !resp["node_errors"]
            .as_object()
            .is_some_and(|x| x.is_empty())
    {
        return Err(e("submission response not accepted"));
    }
    Ok(id.into())
}
#[cfg(feature = "fixture-http")]
fn submit(
    h: &Http,
    state: &Path,
    graph: &Value,
    sha: &str,
    runid: &str,
    output_root: &Path,
) -> R<Value> {
    let intent = state.join("intent.json");
    let resp = state.join("response.json");
    let bound = json!({"schema":"ix.comfy.intent.v1","run_id":runid,"client_id":runid,"port":h.port,"workflow_sha256":sha.to_lowercase(),"output_root":output_root,"mode":"fixture-only"});
    if intent.exists() {
        if load(&intent)? != bound {
            return Err(e("intent binding mismatch"));
        }
        if !resp.exists() {
            return Err(e("AMBIGUOUS intent without response: no resubmit"));
        }
        let r = load(&resp)?;
        let id = bind_response(&r)?;
        return Ok(
            json!({"prompt_id":id,"response":r,"client_id":runid,"submitted_this_call":false}),
        );
    }
    if resp.exists() {
        return Err(e("orphan response"));
    }
    let stats = prep_stats(h)?;
    FixtureGate
        .check("submit_or_reconcile", "ComfyWorkflow", &stats)
        .map_err(e)?;
    // Create-new + sync-before-POST. Concurrent loser never POSTs, crash leaves ambiguity.
    write_new(&intent, &bound)?;
    let r = h.call(
        "POST",
        "/api/prompt",
        Some(&json!({"prompt":graph,"client_id":runid})),
    )?;
    let id = bind_response(&r)?;
    write_new(&resp, &r)?;
    Ok(json!({"prompt_id":id,"response":r,"client_id":runid,"submitted_this_call":true}))
}
fn checked_history(h: &Value, graph: &Value, pid: &str, client: &str) -> R<Value> {
    let a = obj(h)?;
    if a.len() != 1 {
        return Err(e("history cardinality"));
    }
    let j = h.get(pid).ok_or_else(|| e("history key mismatch"))?;
    let p = j["prompt"]
        .as_array()
        .ok_or_else(|| e("history prompt missing"))?;
    if p.len() < 4
        || p[1].as_str() != Some(pid)
        || p[2] != *graph
        || p[3]["client_id"].as_str() != Some(client)
    {
        return Err(e("history graph/client/id mismatch"));
    }
    if j["status"]["completed"] != true || j["status"]["status_str"] != "success" {
        return Err(e("history not successful"));
    }
    Ok(j.clone())
}
#[cfg(feature = "fixture-http")]
fn wait_history(h: &Http, g: &Value, job: &Value, state: &Path) -> R<Value> {
    let pid = s(job, "prompt_id")?;
    let path = format!("/api/history/{pid}");
    let witness = state.join("history.json");
    for _ in 0..6 {
        let v = h.call("GET", &path, None)?;
        if !obj(&v)?.is_empty() {
            let mut j = checked_history(&v, g, pid, s(job, "client_id")?)?;
            if witness.exists() {
                if load(&witness)? != v {
                    return Err(e("recorded history changed"));
                }
            } else {
                write_new(&witness, &v)?
            }
            j["raw_history_sha256"] = json!(hash(&bytes(&witness, JSON_CAP)?));
            return Ok(j);
        }
        thread::sleep(Duration::from_millis(250));
    }
    Err(e(
        "history pending: rerun same state to reconcile, never resubmit",
    ))
}
fn path_guard(root: &Path, sub: &str, file: &str) -> R<PathBuf> {
    if !safe_name(file) || !file.to_ascii_lowercase().ends_with(".mp4") {
        return Err(e("unsafe non-MP4 filename"));
    }
    let mut path = root.to_owned();
    if !sub.is_empty() {
        for component in sub.split(['/', '\\']) {
            if !safe_name(component) {
                return Err(e("unsafe subfolder component"));
            }
            path.push(component);
            if !io(fs::symlink_metadata(&path))?.is_dir() {
                return Err(e("subfolder symlink/not dir"));
            }
        }
    }
    path.push(file);
    if !io(fs::symlink_metadata(&path))?.is_file() {
        return Err(e("artifact symlink/not file"));
    }
    let c = io(fs::canonicalize(path))?;
    if !c.starts_with(root) {
        return Err(e("artifact escapes root"));
    }
    Ok(c)
}
fn probe(p: &Path) -> R<Value> {
    let mut child=io(Command::new("ffprobe").args(["-v","error","-protocol_whitelist","file,pipe","-count_frames","-show_entries","stream=codec_type,width,height,nb_frames,nb_read_frames,avg_frame_rate:format=duration","-of","json"]).arg(p).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn())?;
    let until = Instant::now() + Duration::from_secs(15);
    loop {
        if io(child.try_wait())?.is_some() {
            break;
        }
        if Instant::now() >= until {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e("ffprobe timeout"));
        }
        thread::sleep(Duration::from_millis(25))
    }
    let out = io(child.wait_with_output())?;
    if !out.status.success() || out.stdout.len() > JSON_CAP {
        return Err(e("ffprobe failed"));
    }
    parse(&out.stdout)
}
fn artifact(root: &Path, j: &Value, expected: &Value) -> R<Value> {
    let o = &j["outputs"][s(expected, "sink")?];
    let mut candidates = vec![];
    for k in ["videos", "images", "gifs"] {
        if let Some(a) = o[k].as_array() {
            candidates.extend(a)
        }
    }
    if candidates.len() != 1 {
        return Err(e("exact one output artifact required"));
    }
    let c = candidates[0];
    if c["type"] != "output" {
        return Err(e("not output"));
    }
    let path = path_guard(root, s(c, "subfolder")?, s(c, "filename")?)?;
    let b = bytes(&path, VIDEO_CAP as usize)?;
    if b.len() < 16 || &b[4..8] != b"ftyp" {
        return Err(e("MP4 container signature"));
    }
    let p = probe(&path)?;
    let streams = p["streams"]
        .as_array()
        .ok_or_else(|| e("ffprobe streams"))?;
    if streams.len() != 1 || streams[0]["codec_type"] != "video" {
        return Err(e("expected one video stream, no audio"));
    }
    let v = &streams[0];
    let frames = v["nb_read_frames"]
        .as_str()
        .and_then(|x| x.parse::<u64>().ok())
        .ok_or_else(|| e("frame count"))?;
    let d = p["format"]["duration"]
        .as_str()
        .and_then(|x| x.parse::<f64>().ok())
        .filter(|x| x.is_finite())
        .ok_or_else(|| e("duration"))?;
    if v["width"] != expected["width"]
        || v["height"] != expected["height"]
        || frames != u(expected, "frames")?
        || (d - num(expected, "duration_s")?).abs() > 0.05
    {
        return Err(e("artifact shape mismatch"));
    }
    // Check file didn't change across ffprobe (trusted offline fixture/recorded output root).
    if hash(&bytes(&path, VIDEO_CAP as usize)?) != hash(&b) {
        return Err(e("artifact modified during probe"));
    }
    Ok(
        json!({"filename":c["filename"],"subfolder":c["subfolder"],"bytes":b.len(),"sha256":hash(&b),"frames":frames,"duration_s":d,"width":v["width"],"height":v["height"],"audio_streams":0}),
    )
}
fn parse_csv_line(l: &str) -> Vec<String> {
    l.split(',')
        .map(|s| s.trim_matches('"').trim_end_matches('\r').to_string())
        .collect()
} // observed numeric-only CSV, no embedded commas
fn telemetry(path: &Path, intent: &Value) -> R<Value> {
    let b = bytes(path, JSON_CAP)?;
    let t = std::str::from_utf8(&b).map_err(|_| e("telemetry utf8"))?;
    let mut lines = t.trim_start_matches('\u{feff}').lines();
    let keys = parse_csv_line(lines.next().ok_or_else(|| e("telemetry empty"))?);
    let need = [
        "gpuUsedMiB",
        "ramAvailableBytes",
        "commitBytes",
        "storageReadBytes",
        "processReadBytes",
        "timeUtc",
    ];
    let idx: Vec<_> = need
        .iter()
        .map(|x| {
            keys.iter()
                .position(|k| k == x)
                .ok_or_else(|| e(format!("missing telemetry column {x}")))
        })
        .collect::<R<_>>()?;
    let mut n = 0u64;
    let mut max_gpu = 0;
    let mut min_ram = u64::MAX;
    let mut max_commit = 0;
    let mut disk = u(intent, "diskReadBytes")?;
    let mut reads = u(intent, "processReadBytes")?;
    let mut stamp = String::new();
    for l in lines {
        let v = parse_csv_line(l);
        if v.len() != keys.len() {
            return Err(e("CSV shape"));
        }
        let get = |i: usize| v[idx[i]].parse::<u64>().map_err(|_| e("CSV number"));
        let d = get(3)?;
        let p = get(4)?;
        let time = &v[idx[5]];
        if d < disk || p < reads || time <= &stamp {
            return Err(e("nonmonotonic telemetry"));
        }
        stamp = time.clone();
        disk = d;
        reads = p;
        max_gpu = max_gpu.max(get(0)?);
        min_ram = min_ram.min(get(1)?);
        max_commit = max_commit.max(get(2)?);
        n += 1;
    }
    if n == 0 {
        return Err(e("empty telemetry"));
    }
    Ok(
        json!({"sample_count":n,"sampled_vram_peak_mib":max_gpu,"ram_available_min_bytes":min_ram,"commit_peak_bytes":max_commit,"storage_read_delta_bytes":disk-u(intent,"diskReadBytes")?,"process_read_delta_bytes":reads-u(intent,"processReadBytes")?,"telemetry_sha256":hash(&b),"physical_reads_scope":"whole storage volume, not attributable solely to process"}),
    )
}
fn final_record(mode: &str, sha: &str, job: &Value, artifact: &Value, t: &Value) -> Value {
    json!({"schema":"ix.comfy.receipt.v1","mode":mode,"workflow_sha256":sha.to_lowercase(),"prompt_id":job["prompt_id"],"client_id":job["client_id"],"artifact":artifact,"telemetry":t,"promotion":"HOLD","pixel_equivalence":"NOT_MEASURED"})
}
fn print_result(dag: &ix_pipeline::dag::Dag<ix_pipeline::executor::PipelineNode>) -> R<()> {
    let r = execute(dag, &HashMap::new(), &NoCache)?;
    let v = json!({"ix_source":IX_SHA,"ix_runtime":"ix-pipeline native Rust","nodes_executed":r.node_results.len(),"levels":r.execution_order,"cache_hits":r.cache_hits,"result":r.output("receipt").ok_or_else(||e("receipt absent"))?});
    println!(
        "{}",
        serde_json::to_string_pretty(&v).map_err(|x| e(x.to_string()))?
    );
    Ok(())
}
#[cfg(feature = "fixture-http")]
fn fixture(args: &[String]) -> R<()> {
    if args.len() != 8 {
        return Err(e(
            "usage fixture WORKFLOW SHA STATE OUTPUT_ROOT PORT RUN_ID TELEMETRY BASELINE",
        ));
    }
    let g = workflow(Path::new(&args[0]), &args[1])?;
    let sha = args[1].clone();
    let state = dir(Path::new(&args[2]))?;
    let root = dir(Path::new(&args[3]))?;
    let port = args[4].parse::<u16>().map_err(|_| e("bad port"))?;
    if port < 1024 {
        return Err(e("port range"));
    }
    let id = args[5].clone();
    if !safe_id(&id) {
        return Err(e("bad run id"));
    }
    let telem = PathBuf::from(&args[6]);
    let base_raw = bytes(Path::new(&args[7]), JSON_CAP)?;
    let base = parse(&base_raw)?;
    if s(&base, "client_id")? != id {
        return Err(e("baseline client mismatch"));
    }
    let base_sha = hash(&base_raw);
    let http = Http { port };
    let hc = http.clone();
    let hs = http.clone();
    let history_state = state.clone();
    let g2 = g.clone();
    let g3 = g.clone();
    let sha2 = sha.clone();
    let root2 = root.clone();
    let dag = PipelineBuilder::new()
        .source("workflow_pin", move || Ok(g.clone()))
        .node("validate_catalog", |b| {
            b.input("workflow", "workflow_pin")
                .no_cache()
                .compute(move |i| {
                    let cat = hc.call("GET", "/api/object_info", None)?;
                    validate_graph(&i["workflow"], Some(&cat))
                })
        })
        .node("submit_or_reconcile", |b| {
            b.input("workflow", "workflow_pin")
                .input("validated", "validate_catalog")
                .no_cache()
                .compute(move |i| {
                    if i["validated"]["nodes"] != 7 {
                        return Err(e("validation missing"));
                    }
                    submit(&hs, &state, &i["workflow"], &sha2, &id, &root2)
                })
        })
        .node("history_binding", |b| {
            b.input("job", "submit_or_reconcile")
                .no_cache()
                .compute(move |i| wait_history(&http, &g2, &i["job"], &history_state))
        })
        .node("artifact_verification", |b| {
            b.input("history", "history_binding")
                .input("expected", "validate_catalog")
                .no_cache()
                .compute(move |i| artifact(&root, &i["history"], &i["expected"]))
        })
        .node("telemetry", |b| {
            b.input("history", "history_binding")
                .no_cache()
                .compute(move |_| telemetry(&telem, &base))
        })
        .node("receipt", |b| {
            b.input("job", "submit_or_reconcile")
                .input("history", "history_binding")
                .input("artifact", "artifact_verification")
                .input("telemetry", "telemetry")
                .compute(move |i| {
                    validate_graph(&g3, None)?;
                    let mut r = final_record(
                        "fixture-only",
                        &sha,
                        &i["job"],
                        &i["artifact"],
                        &i["telemetry"],
                    );
                    r["history_sha256"] = i["history"]["raw_history_sha256"].clone();
                    r["baseline_sha256"] = json!(base_sha);
                    r["response_sha256"] = json!(hash(
                        &serde_json::to_vec_pretty(&i["job"]["response"])
                            .map_err(|x| e(x.to_string()))?
                    ));
                    Ok(r)
                })
        })
        .build()
        .map_err(|x| e(x.to_string()))?;
    print_result(&dag)
}
fn replay(args: &[String]) -> R<()> {
    if args.len() != 7 {
        return Err(e(
            "usage replay WORKFLOW SHA RESPONSE HISTORY INTENT OUTPUT_ROOT TELEMETRY",
        ));
    }
    let g = workflow(Path::new(&args[0]), &args[1])?;
    let sha = args[1].clone();
    let rp = PathBuf::from(&args[2]);
    let hp = PathBuf::from(&args[3]);
    let intent_raw = bytes(Path::new(&args[4]), JSON_CAP)?;
    let intent = parse(&intent_raw)?;
    let intent_sha = hash(&intent_raw);
    let root = dir(Path::new(&args[5]))?;
    let t = PathBuf::from(&args[6]);
    let b = intent.clone();
    let g2 = g.clone();
    let dag=PipelineBuilder::new().source("workflow_pin",move||Ok(g.clone())).node("validate_graph",|b|b.input("graph","workflow_pin").compute(|i|validate_graph(&i["graph"],None)))
 .node("recorded_response",|b|b.input("validated","validate_graph").no_cache().compute(move |_|{let raw=bytes(&rp,JSON_CAP)?;let response=parse(&raw)?;Ok(json!({"prompt_id":bind_response(&response)?,"client_id":s(&intent,"client_id")?,"response_sha256":hash(&raw)}))}))
 .node("history_binding",|b|b.input("job","recorded_response").no_cache().compute(move|i|{let raw=bytes(&hp,JSON_CAP)?;let mut j=checked_history(&parse(&raw)?,&g2,s(&i["job"],"prompt_id")?,s(&i["job"],"client_id")?)?;j["raw_history_sha256"]=json!(hash(&raw));Ok(j)}))
 .node("artifact_verification",|b|b.input("history","history_binding").input("expected","validate_graph").no_cache().compute(move|i|artifact(&root,&i["history"],&i["expected"])))
 .node("telemetry",|x|x.input("history","history_binding").no_cache().compute(move |_|telemetry(&t,&b)))
 .node("receipt",|x|x.input("job","recorded_response").input("history","history_binding").input("artifact","artifact_verification").input("telemetry","telemetry").compute(move|i|{let mut r=final_record("recorded-read-only",&sha,&i["job"],&i["artifact"],&i["telemetry"]);r["history_sha256"]=i["history"]["raw_history_sha256"].clone();r["response_sha256"]=i["job"]["response_sha256"].clone();r["baseline_sha256"]=json!(intent_sha);Ok(r)})).build().map_err(|x|e(x.to_string()))?;
    print_result(&dag)
}
fn main() {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let r=match a.first().map(String::as_str){#[cfg(feature="fixture-http")] Some("fixture")=>fixture(&a[1..]),Some("replay")=>replay(&a[1..]),Some("cpu-replay")=>cpu_coupon::run(&a[1..]),_=>Err(e("usage: replay|cpu-replay (fixture requires explicit test feature; live submission unsupported)"))};
    if let Err(err) = r {
        eprintln!("{err}");
        std::process::exit(1)
    }
}
