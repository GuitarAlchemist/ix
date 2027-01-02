use ix_agent_core::AgentAction;
use ix_approval::{classify_action_kind, ActionKind, ApprovalMiddleware};
use ix_pipeline::gate::StageGate;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    path::Path,
};

const IX_SOURCE: &str = "b5ecdae90b0c6450d8514486cd7147c37f672462";
const GIB: u64 = 1073741824;
const MAX_FILE: u64 = 1024 * 1024;
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn canonical(v: &Value) -> String {
    sha(&serde_json::to_vec(v).expect("json"))
}
fn is_sha(s: &str) -> bool {
    s.len() == 64
        && s.bytes().any(|c| c != b'0')
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn bounded(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b".:_-".contains(&c))
}
fn require(b: bool, e: &str) -> Result<(), String> {
    if b {
        Ok(())
    } else {
        Err(e.into())
    }
}
fn load(p: &str, pin: &str) -> Result<(Vec<u8>, Value), String> {
    require(is_sha(pin), "malformed-trust-pin")?;
    let meta = std::fs::symlink_metadata(Path::new(p)).map_err(|_| "input-unavailable")?;
    require(
        meta.file_type().is_file() && meta.len() <= MAX_FILE,
        "input-not-regular-or-oversize",
    )?;
    let f = std::fs::File::open(p).map_err(|_| "input-unavailable")?;
    let mut b = Vec::new();
    f.take(MAX_FILE + 1)
        .read_to_end(&mut b)
        .map_err(|_| "input-read-error")?;
    require(b.len() as u64 <= MAX_FILE, "input-oversize")?;
    require(sha(&b) == pin, "raw-trust-pin-mismatch")?;
    let v = serde_json::from_slice::<Unique>(&b)
        .map_err(|_| "invalid-or-duplicate-json")?
        .0;
    Ok((b, v))
}
struct Unique(Value);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(f, "unique JSON")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_none<E: serde::de::Error>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut out = vec![];
                while let Some(x) = a.next_element::<Unique>()? {
                    out.push(x.0);
                }
                Ok(Unique(json!(out)))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut out = serde_json::Map::new();
                while let Some((k, x)) = a.next_entry::<String, Unique>()? {
                    if out.insert(k, x.0).is_some() {
                        return Err(serde::de::Error::custom("duplicate key"));
                    }
                }
                Ok(Unique(Value::Object(out)))
            }
        }
        d.deserialize_any(V)
    }
}
#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
enum Device {
    Cpu,
    Gpu,
}
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Budget {
    min_vram_mib: u64,
    min_ram_bytes: u64,
    min_disk_bytes: u64,
    wall_ms: u64,
    max_runs: u64,
    paid_cost_micros: u64,
    external_calls: u64,
    auto_promote: bool,
}
#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
struct Model {
    id: String,
    sha256: String,
    provenance_sha256: String,
}
#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
struct ModelPin {
    sha256: String,
    provenance_sha256: String,
}
#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    ir_sha256: String,
    ir_canonical_sha256: String,
    policy_sha256: String,
    observation_sha256: String,
    backend: String,
    host: String,
    version: String,
    catalog_sha256: String,
    capabilities_sha256: String,
    device: Device,
    disk_volume_id: String,
    budget: Budget,
    estimated_wall_ms: u64,
    deadline_unix_ms: u64,
    cost_evidence_sha256: String,
    models: Vec<Model>,
    source_sha256: String,
    execution_authorized: bool,
}
#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
struct Policy {
    schema: String,
    host: String,
    version: String,
    backend: String,
    catalog_sha256: String,
    capabilities_sha256: String,
    device: Device,
    disk_volume_id: String,
    allowed_compute_kinds: BTreeSet<String>,
    allowed_models: BTreeMap<String, ModelPin>,
    source_sha256: String,
    ir_canonical_sha256: String,
    cost_evidence_sha256: String,
    min_vram_mib: u64,
    min_ram_bytes: u64,
    min_disk_bytes: u64,
    max_wall_ms: u64,
    max_observation_age_ms: u64,
}
#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    observation_kind: String,
    observed_unix_ms: u64,
    host: String,
    backend: String,
    version: String,
    catalog_sha256: String,
    capabilities_sha256: String,
    device: Device,
    disk_volume_id: String,
    ram_free_bytes: u64,
    disk_free_bytes: u64,
    vram_free_mib: u64,
    vram_total_mib: u64,
    active_gpu_jobs: u64,
    backend_queue_running: u64,
    backend_queue_pending: u64,
    offline: bool,
    partner_nodes_disabled: bool,
    models: BTreeMap<String, String>,
    evidence_sha256: String,
}
struct PreparationOnly;
impl StageGate for PreparationOnly {
    fn check(&self, _stage_id: &str, _skill: &str, _resolved_args: &Value) -> Result<(), String> {
        Err("R04 stage execution forbidden: no effect admission/dispatch/approval in preparation coupon".into())
    }
}
fn decode<T: serde::de::DeserializeOwned>(v: Value, e: &str) -> Result<T, String> {
    serde_json::from_value(v).map_err(|_| e.into())
}
fn check_ir(ir: &Value, plan: &Plan, pol: &Policy) -> Result<(), String> {
    let mut copy = ir.clone();
    let map = copy.as_object_mut().ok_or("invalid-ir")?;
    require(
        map.remove("canonical_sha256")
            .as_ref()
            .and_then(Value::as_str)
            == Some(plan.ir_canonical_sha256.as_str()),
        "ir-canonical-pin-mismatch",
    )?;
    require(
        canonical(&copy) == plan.ir_canonical_sha256,
        "ir-canonical-digest-mismatch",
    )?;
    require(
        ir["schema"] == "ix.graph.ir.v1"
            && ir["execution_authorized"] == false
            && ir["ix_source"] == IX_SOURCE,
        "ir-schema-source-or-authority",
    )?;
    require(
        ir["catalog_sha256"] == plan.catalog_sha256 && ir["source_sha256"] == plan.source_sha256,
        "ir-backend-snapshot-mismatch",
    )?;
    require(ir["origin"] == "comfy-api", "ir-origin-not-comfy")?;
    require(
        ir["provenance"]["status"] == "verified",
        "ir-provenance-not-verified",
    )?;
    let nodes = ir["nodes"].as_array().ok_or("invalid-ir-nodes")?;
    require(!nodes.is_empty() && nodes.len() <= 128, "ir-node-bound")?;
    let mut ids = BTreeSet::new();
    let mut inputs = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    for n in nodes {
        let id = n["id"].as_str().ok_or("invalid-ir-id")?;
        let kind = n["kind"].as_str().ok_or("invalid-ir-kind")?;
        require(bounded(id) && ids.insert(id), "ir-id-invalid-or-duplicate")?;
        require(
            n["backend"] == "comfy"
                && n["effect"] == "compute"
                && pol.allowed_compute_kinds.contains(kind)
                && !matches!(kind, "IXPipeline" | "SaveVideo" | "SaveImage"),
            "unknown-or-external-effect",
        )?;
        require(
            n["effect_basis"]
                .as_str()
                .is_some_and(|s| !s.is_empty() && s.len() <= 512),
            "missing-effect-basis",
        )?;
        for field in ["inputs", "outputs"] {
            let ports = n[field].as_array().ok_or("invalid-ir-ports")?;
            require(ports.len() <= 256, "ir-port-bound")?;
            for port in ports {
                let pname = port["name"].as_str().ok_or("invalid-ir-port-name")?;
                let ptype = port["type"].as_str().ok_or("unverified-ir-port")?;
                require(
                    port["status"] == "verified"
                        && bounded(pname)
                        && bounded(ptype)
                        && ptype != "unknown"
                        && ptype != "*"
                        && !ptype.contains(','),
                    "unverified-ir-port",
                )?;
                let map = if field == "inputs" {
                    &mut inputs
                } else {
                    &mut outputs
                };
                require(
                    map.insert((id, pname), ptype).is_none(),
                    "duplicate-ir-port",
                )?;
            }
        }
    }
    let edges = ir["edges"].as_array().ok_or("invalid-ir-edges")?;
    require(edges.len() <= 1024, "ir-edge-bound")?;
    let order = ir["topological_order"]
        .as_array()
        .ok_or("invalid-ir-order")?;
    let mut rank = BTreeMap::new();
    for (i, id) in order.iter().enumerate() {
        let id = id.as_str().ok_or("invalid-ir-order")?;
        require(
            ids.contains(id) && rank.insert(id, i).is_none(),
            "ir-order-not-permutation",
        )?;
    }
    require(rank.len() == ids.len(), "ir-order-not-permutation")?;
    let mut sinks = BTreeSet::new();
    for edge in edges {
        let (a, b) = (
            edge["from_node"].as_str().ok_or("invalid-ir-edge")?,
            edge["to_node"].as_str().ok_or("invalid-ir-edge")?,
        );
        require(
            rank.get(a).zip(rank.get(b)).is_some_and(|(x, y)| x < y)
                && edge["validation"] == "verified"
                && edge["kind"] == "data",
            "invalid-ir-edge-or-cycle",
        )?;
        let fp = edge["from_port"].as_str().ok_or("invalid-ir-edge-port")?;
        let tp = edge["to_port"].as_str().ok_or("invalid-ir-edge-port")?;
        let st = outputs
            .get(&(a, fp))
            .copied()
            .ok_or("invalid-ir-edge-port")?;
        let tt = inputs
            .get(&(b, tp))
            .copied()
            .ok_or("invalid-ir-edge-port")?;
        require(
            st == tt
                && edge["source_type"] == st
                && edge["target_type"] == tt
                && sinks.insert((b, tp)),
            "ir-edge-type-or-duplicate",
        )?;
    }
    Ok(())
}
fn evaluate(
    ir: &Value,
    plan: &Plan,
    pol: &Policy,
    obs: &Observation,
    now: u64,
    trust_mode: &str,
    pins: &[&str],
) -> Result<(), String> {
    require(
        plan.schema == "ix.comfy.resource-plan.v1"
            && pol.schema == "ix.comfy.resource-policy.v1"
            && obs.schema == "ix.comfy.resource-observation.v1",
        "schema-mismatch",
    )?;
    require(
        trust_mode == "fixture" || trust_mode == "live" || trust_mode == "historical",
        "invalid-trust-mode",
    )?;
    require(
        plan.policy_sha256 == pins[1]
            && plan.observation_sha256 == pins[2]
            && plan.ir_sha256 == pins[0],
        "plan-input-binding-mismatch",
    )?;
    require(!plan.execution_authorized, "plan-execution-forbidden")?;
    require(
        [
            &plan.ir_canonical_sha256,
            &plan.catalog_sha256,
            &plan.capabilities_sha256,
            &plan.source_sha256,
            &plan.cost_evidence_sha256,
            &obs.evidence_sha256,
        ]
        .iter()
        .all(|s| is_sha(s)),
        "invalid-digest",
    )?;
    require(
        [&plan.host, &plan.version].iter().all(|s| bounded(s)) && plan.backend == "comfyui",
        "backend-host-or-version-invalid",
    )?;
    require(
        plan.host == pol.host
            && plan.host == obs.host
            && plan.version == pol.version
            && plan.version == obs.version
            && plan.backend == pol.backend
            && plan.backend == obs.backend
            && plan.device == pol.device
            && plan.device == obs.device,
        "host-backend-version-device-mismatch",
    )?;
    require(
        bounded(&plan.disk_volume_id)
            && plan.disk_volume_id == pol.disk_volume_id
            && plan.disk_volume_id == obs.disk_volume_id,
        "disk-volume-mismatch",
    )?;
    require(
        plan.catalog_sha256 == pol.catalog_sha256
            && plan.catalog_sha256 == obs.catalog_sha256
            && plan.capabilities_sha256 == pol.capabilities_sha256
            && plan.capabilities_sha256 == obs.capabilities_sha256,
        "snapshot-or-capability-mismatch",
    )?;
    require(
        plan.source_sha256 == pol.source_sha256
            && plan.ir_canonical_sha256 == pol.ir_canonical_sha256
            && plan.cost_evidence_sha256 == pol.cost_evidence_sha256,
        "policy-plan-source-or-cost-pin-mismatch",
    )?;
    require(
        obs.observation_kind
            == match trust_mode {
                "fixture" => "synthetic-fixture",
                "live" => "live-trusted",
                "historical" => "historical",
                _ => "",
            },
        "observation-trust-kind-mismatch",
    )?;
    require(
        trust_mode != "historical",
        "historical-observation-not-admissible",
    )?;
    require(
        pol.max_observation_age_ms > 0 && pol.max_observation_age_ms <= 30000,
        "policy-freshness-outside-bound",
    )?;
    require(
        now >= obs.observed_unix_ms && now - obs.observed_unix_ms <= pol.max_observation_age_ms,
        "stale-or-future-observation",
    )?;
    require(
        obs.offline
            && obs.partner_nodes_disabled
            && obs.backend_queue_running == 0
            && obs.backend_queue_pending == 0,
        "active-queue-or-external-backend",
    )?;
    require(obs.active_gpu_jobs == 0, "active-gpu-job")?;
    let b = &plan.budget;
    require(
        b.max_runs == 1 && b.paid_cost_micros == 0 && b.external_calls == 0 && !b.auto_promote,
        "run-effect-budget-invalid",
    )?;
    require(
        pol.max_wall_ms > 0
            && pol.max_wall_ms <= 3600000
            && b.wall_ms > 0
            && b.wall_ms <= pol.max_wall_ms
            && plan.estimated_wall_ms > 0
            && plan.estimated_wall_ms <= b.wall_ms,
        "unknown-or-invalid-wall-budget",
    )?;
    require(
        plan.deadline_unix_ms >= now
            && plan.deadline_unix_ms - now >= b.wall_ms
            && plan.deadline_unix_ms - now <= pol.max_wall_ms,
        "wall-deadline-invalid",
    )?;
    require(
        pol.min_ram_bytes >= GIB
            && pol.min_disk_bytes >= GIB
            && b.min_ram_bytes >= pol.min_ram_bytes
            && b.min_disk_bytes >= pol.min_disk_bytes
            && b.min_ram_bytes <= obs.ram_free_bytes
            && b.min_disk_bytes <= obs.disk_free_bytes
            && obs.ram_free_bytes <= 2 * 1024 * GIB
            && obs.disk_free_bytes <= 100 * 1024 * GIB,
        "ram-disk-budget-or-observation",
    )?;
    match plan.device {
        Device::Cpu => require(
            b.min_vram_mib == 0
                && pol.min_vram_mib == 0
                && obs.vram_free_mib == 0
                && obs.vram_total_mib == 0,
            "cpu-vram-must-be-zero",
        )?,
        Device::Gpu => require(
            pol.min_vram_mib >= 12000
                && b.min_vram_mib >= pol.min_vram_mib
                && b.min_vram_mib <= obs.vram_free_mib
                && obs.vram_free_mib <= obs.vram_total_mib
                && obs.vram_total_mib <= 1024 * 1024,
            "gpu-vram-budget-or-observation",
        )?,
    }
    require(
        plan.models.len() <= 16 && pol.allowed_models.len() <= 16 && obs.models.len() <= 16,
        "model-bound",
    )?;
    let mut models = BTreeMap::new();
    for m in &plan.models {
        require(
            bounded(&m.id)
                && is_sha(&m.sha256)
                && is_sha(&m.provenance_sha256)
                && models.insert(m.id.clone(), m.sha256.clone()).is_none(),
            "unknown-or-invalid-model-provenance",
        )?;
        require(
            pol.allowed_models.get(&m.id).is_some_and(|p| {
                p.provenance_sha256 == m.provenance_sha256 && p.sha256 == m.sha256
            }),
            "model-provenance-policy-mismatch",
        )?;
    }
    require(
        models == obs.models && models.len() == pol.allowed_models.len(),
        "model-snapshot-mismatch",
    )?;
    if plan.device == Device::Gpu {
        require(!models.is_empty(), "gpu-model-provenance-required")?;
    }
    require(
        !pol.allowed_compute_kinds.is_empty()
            && pol.allowed_compute_kinds.len() <= 128
            && pol.allowed_compute_kinds.iter().all(|x| bounded(x)),
        "invalid-capability-allowlist",
    )?;
    check_ir(ir, plan, pol)?;
    Ok(())
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 12 || a[1] != "prepare" {
        eprintln!("usage: prepare IR IR_SHA POLICY POLICY_SHA OBS OBS_SHA PLAN PLAN_SHA NOW_UNIX_MS fixture|live|historical");
        std::process::exit(2);
    }
    let pins = [a[3].as_str(), a[5].as_str(), a[7].as_str(), a[9].as_str()];
    let now = a[10].parse::<u64>().unwrap_or(0);
    let trust_mode = &a[11];
    let result = (|| -> Result<(), String> {
        require(now > 0, "invalid-trusted-clock")?;
        if trust_mode == "live" {
            let wall = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|_| "clock-unavailable")?
                .as_millis() as u64;
            require(now.abs_diff(wall) <= 2000, "live-clock-not-current")?;
        }
        let (_, ir) = load(&a[2], pins[0])?;
        let (_, pol) = load(&a[4], pins[1])?;
        let (_, obs) = load(&a[6], pins[2])?;
        let (_, plan) = load(&a[8], pins[3])?;
        evaluate(
            &ir,
            &decode(plan, "invalid-plan-fields")?,
            &decode(pol, "invalid-policy-fields")?,
            &decode(obs, "invalid-or-partial-observation")?,
            now,
            trust_mode,
            &pins,
        )
    })();
    let stage_denial = PreparationOnly
        .check("comfy_submit", "comfy_submit", &json!({}))
        .is_err();
    let unknown_approval = matches!(classify_action_kind("comfy_submit"), ActionKind::Unknown);
    let approval = ApprovalMiddleware::with_defaults().classify(&AgentAction::InvokeTool {
        tool_name: "comfy_submit".into(),
        params: json!({}),
        ordinal: 0,
        target_hint: None,
    });
    let ready =
        result.is_ok() && stage_denial && unknown_approval && approval.tier.requires_approval();
    let mut receipt = json!({"schema":"ix.comfy.resource-preparation-receipt.v1","status":if ready {if trust_mode=="fixture"{"fixture-prepared"}else{"prepared"}}else{"hold"},"reason":result.err(),"trust_mode":trust_mode,"evaluated_unix_ms":now,"ir_sha256":pins[0],"policy_sha256":pins[1],"observation_sha256":pins[2],"plan_sha256":pins[3],"ix_source":IX_SOURCE,"execution_authorized":false,"executed":false,"max_run_grants":0,"native_stage_gate_denied":stage_denial,"ix_approval_unknown":unknown_approval,"ix_approval_tier":approval.tier.name(),"ix_approval_required":approval.tier.requires_approval(),"promotion":"hold"});
    receipt["receipt_sha256"] = json!(canonical(&receipt));
    println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
    if !ready {
        std::process::exit(3);
    }
}
