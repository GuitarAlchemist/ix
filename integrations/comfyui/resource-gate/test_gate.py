"""CLI oracle harness; all positive observations SIMULATED. No server/runtime execution."""
import copy, hashlib, json, pathlib, subprocess, tempfile, os
ROOT=pathlib.Path(__file__).resolve().parent
BIN=pathlib.Path(os.environ.get('IX_COMFY_RESOURCE_GATE_BIN', ROOT/'target/debug'/('ix-comfy-resource-gate.exe' if os.name=='nt' else 'ix-comfy-resource-gate'))).resolve()
IX="b5ecdae90b0c6450d8514486cd7147c37f672462"
def digest(b): return hashlib.sha256(b).hexdigest()
def compact(x): return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def dummy(s): return digest(s.encode())
def irseal(x):
    x.pop("canonical_sha256",None); x["canonical_sha256"]=digest(compact(x)); return x
NOW=1700000000000
GiB=1073741824
def fixture(gpu=False):
    cat,cap=dummy("catalog-synthetic"),dummy("capabilities-synthetic")
    ir=irseal(dict(schema="ix.graph.ir.v1",origin="comfy-api",source_sha256=dummy("synthetic-source"),
       catalog_sha256=cat,import_witness_sha256=dummy("synthetic-import"),ix_source=IX,
       nodes=[dict(id="1",kind="FixtureGpuCompute" if gpu else "FixtureCpuCompute",backend="comfy",effect="compute",effect_basis="synthetic explicitly measured capability",inputs=[dict(name="samples",type="STRING",status="verified")],outputs=[dict(name="result",type="STRING",status="verified")],measurement=dict(status="unmeasured",duration_ms=None,source=None))],
       edges=[],topological_order=["1"],levels=[["1"]],provenance=dict(status="verified"),execution_authorized=False))
    mode="gpu" if gpu else "cpu"
    common=dict(backend="comfyui",host="fixture-host",version="0.50.0",catalog_sha256=cat,capabilities_sha256=cap,device=mode,disk_volume_id="fixture-disk")
    pol=dict(schema="ix.comfy.resource-policy.v1",**common,allowed_compute_kinds=[ir["nodes"][0]["kind"]],allowed_models={"fixture-model":{"sha256":dummy("fixture-model"),"provenance_sha256":dummy("fixture-provenance")}} if gpu else {},source_sha256=ir["source_sha256"],ir_canonical_sha256=ir["canonical_sha256"],cost_evidence_sha256=dummy("fixture-cost"),min_vram_mib=12000 if gpu else 0,min_ram_bytes=4*GiB,min_disk_bytes=8*GiB,max_wall_ms=600000,max_observation_age_ms=30000)
    obs=dict(schema="ix.comfy.resource-observation.v1",**common,observation_kind="synthetic-fixture",observed_unix_ms=NOW-1000,ram_free_bytes=16*GiB,disk_free_bytes=40*GiB,vram_free_mib=13000 if gpu else 0,vram_total_mib=16000 if gpu else 0,active_gpu_jobs=0,backend_queue_running=0,backend_queue_pending=0,offline=True,partner_nodes_disabled=True,models={"fixture-model":dummy("fixture-model")} if gpu else {},evidence_sha256=dummy("synthetic-evidence"))
    plan=dict(schema="ix.comfy.resource-plan.v1",**common,ir_canonical_sha256=ir["canonical_sha256"],budget=dict(min_vram_mib=pol["min_vram_mib"],min_ram_bytes=pol["min_ram_bytes"],min_disk_bytes=pol["min_disk_bytes"],wall_ms=400000,max_runs=1,paid_cost_micros=0,external_calls=0,auto_promote=False),estimated_wall_ms=300000,deadline_unix_ms=NOW+400000,cost_evidence_sha256=dummy("fixture-cost"),models=[dict(id="fixture-model",sha256=dummy("fixture-model"),provenance_sha256=dummy("fixture-provenance"))] if gpu else [],source_sha256=ir["source_sha256"],execution_authorized=False)
    return ir,pol,obs,plan
def run(values, name, expected=None, *, trust="fixture", obsraw=None, bad_pin=False, bad_plan_binding=False, raw_ir=False, clock=NOW, ):
    ir,pol,obs,plan=copy.deepcopy(values)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        if not raw_ir: irseal(ir)
        plan["ir_canonical_sha256"]=ir["canonical_sha256"]
        pol["ir_canonical_sha256"]=ir["canonical_sha256"]
        raws=[compact(ir),compact(pol),obsraw if obsraw is not None else compact(obs)]
        for key,b in zip(("ir_sha256","policy_sha256","observation_sha256"),raws): plan[key]=digest(b)
        if bad_plan_binding: plan["observation_sha256"]="0"*64
        raws.append(compact(plan))
        args=[str(BIN),"prepare"]
        for index,(fname,b) in enumerate(zip(("ir.json","policy.json","observation.json","plan.json"),raws)):
            p=d/fname;p.write_bytes(b);args += [str(p),("f"*64 if bad_pin and index==2 else digest(b))]
        args.extend((str(clock),trust))
        result=subprocess.run(args,check=False,capture_output=True)
        receipt=json.loads(result.stdout)
        pin=receipt.pop("receipt_sha256")
        assert digest(compact(receipt))==pin,(name,"receipt digest")
        receipt["receipt_sha256"]=pin
        assert receipt["execution_authorized"] is False and receipt["executed"] is False and receipt["max_run_grants"]==0 and receipt["native_stage_gate_denied"] is True and receipt["ix_approval_unknown"] is True and receipt["ix_approval_tier"]=="tier_three" and receipt["ix_approval_required"] is True,(name,receipt)
        if expected is None:
            assert result.returncode==0 and receipt["status"]=="fixture-prepared",(name,receipt)
        else:
            assert result.returncode==3 and receipt["status"]=="hold" and receipt["reason"]==expected,(name,expected,receipt)
        return receipt
def mut(name,index,path,value,reason,gpu=False):
    a=fixture(gpu)
    d=a[index]
    for field in path[:-1]: d=d[field]
    if value=="DELETE":d.pop(path[-1])
    else:d[path[-1]]=value
    run(a,name,reason);return name

if __name__=="__main__":
    passed=[]
    for name,gpu in [("simulated-cpu",False),("simulated-gpu",True)]:
        r=run(fixture(gpu),name); assert r==run(fixture(gpu),name)
        passed.append(name+" deterministic replay")
    cases=[
    ("stale",2,["observed_unix_ms"],NOW-30001,"stale-or-future-observation"),
    ("future",2,["observed_unix_ms"],NOW+1,"stale-or-future-observation"),
    ("missing-idle",2,["active_gpu_jobs"],"DELETE","invalid-or-partial-observation"),
    ("active-gpu",2,["active_gpu_jobs"],1,"active-gpu-job"),
    ("queue-running",2,["backend_queue_running"],1,"active-queue-or-external-backend"),
    ("queue-pending",2,["backend_queue_pending"],1,"active-queue-or-external-backend"),
    ("online",2,["offline"],False,"active-queue-or-external-backend"),
    ("partner-nodes",2,["partner_nodes_disabled"],False,"active-queue-or-external-backend"),
    ("other-host",2,["host"],"other-host","host-backend-version-device-mismatch"),
    ("other-version",2,["version"],"0.51.0","host-backend-version-device-mismatch"),
    ("other-device",2,["device"],"gpu","host-backend-version-device-mismatch"),
    ("other-catalog",2,["catalog_sha256"],"f"*64,"snapshot-or-capability-mismatch"),
    ("other-capability",2,["capabilities_sha256"],"f"*64,"snapshot-or-capability-mismatch"),
    ("ram-low",2,["ram_free_bytes"],1,"ram-disk-budget-or-observation"),
    ("disk-low",2,["disk_free_bytes"],1,"ram-disk-budget-or-observation"),
    ("other-disk",2,["disk_volume_id"],"other-disk","disk-volume-mismatch"),
    ("ram-negative",2,["ram_free_bytes"],-1,"invalid-or-partial-observation"),
    ("ram-float",2,["ram_free_bytes"],1.1,"invalid-or-partial-observation"),
    ("cost-negative",3,["budget","paid_cost_micros"],-1,"invalid-plan-fields"),
    ("cost-positive",3,["budget","paid_cost_micros"],1,"run-effect-budget-invalid"),
    ("external",3,["budget","external_calls"],1,"run-effect-budget-invalid"),
    ("promotion",3,["budget","auto_promote"],True,"run-effect-budget-invalid"),
    ("runs",3,["budget","max_runs"],2,"run-effect-budget-invalid"),
    ("wall-unmeasured",3,["estimated_wall_ms"],None,"invalid-plan-fields"),
    ("wall-zero",3,["estimated_wall_ms"],0,"unknown-or-invalid-wall-budget"),
    ("wall-excess",3,["estimated_wall_ms"],400001,"unknown-or-invalid-wall-budget"),
    ("deadline",3,["deadline_unix_ms"],NOW+399999,"wall-deadline-invalid"),
    ("cost-pin",3,["cost_evidence_sha256"],"f"*64,"policy-plan-source-or-cost-pin-mismatch"),
    ("policy-source",1,["source_sha256"],"f"*64,"policy-plan-source-or-cost-pin-mismatch"),
    ("authorize-plan",3,["execution_authorized"],True,"plan-execution-forbidden"),
    ("authorize-ir",0,["execution_authorized"],True,"ir-schema-source-or-authority"),
    ("cpu-vram",2,["vram_free_mib"],1,"cpu-vram-must-be-zero"),
    ("unknown-effect",0,["nodes",0,"effect"],"unknown","unknown-or-external-effect"),
    ("external-effect",0,["nodes",0,"effect"],"external-declared","unknown-or-external-effect"),
    ("unknown-kind",0,["nodes",0,"kind"],"ArbitraryTool","unknown-or-external-effect"),
    ("partial-provenance",0,["provenance","status"],"partial","ir-provenance-not-verified"),
    ("unknown-port",0,["nodes",0,"inputs",0,"status"],"unknown","unverified-ir-port"),
    ("wrong-order",0,["topological_order"],[],"ir-order-not-permutation"),
    ("unbounded-port",0,["nodes",0,"inputs",0,"type"],"*","unverified-ir-port"),
    ("empty-basis",0,["nodes",0,"effect_basis"],"","missing-effect-basis"),
    ]
    for c in cases: passed.append(mut(*c))
    for c in [
    ("gpu-vram-low",2,["vram_free_mib"],11999,"gpu-vram-budget-or-observation"),
    ("gpu-vram-impossible",2,["vram_free_mib"],16001,"gpu-vram-budget-or-observation"),
    ("gpu-model-digest",2,["models","fixture-model"],"f"*64,"model-snapshot-mismatch"),
    ("gpu-provenance",3,["models",0,"provenance_sha256"],"f"*64,"model-provenance-policy-mismatch"),
    ("gpu-model-missing",3,["models"],[],"model-snapshot-mismatch"),
    ]: passed.append(mut(*c,gpu=True))
    run(fixture(),"raw-pin","raw-trust-pin-mismatch",bad_pin=True);passed.append("raw-pin")
    run(fixture(),"plan-binding","plan-input-binding-mismatch",bad_plan_binding=True);passed.append("plan-binding")
    a=fixture();a[0]["nodes"][0]["id"]="9";run(a,"canonical-pin","ir-canonical-digest-mismatch",raw_ir=True);passed.append("canonical-pin")
    run(fixture(),"duplicate-json","invalid-or-duplicate-json",obsraw=b'{"a":1,"a":2}');passed.append("duplicate-json")
    run(fixture(),"oversize","input-not-regular-or-oversize",obsraw=b' '*1048577);passed.append("oversize")
    a=fixture();a[2]["observation_kind"]="historical";run(a,"historical","historical-observation-not-admissible",trust="historical");passed.append("historical")
    import time
    run(fixture(),"trust-kind","observation-trust-kind-mismatch",trust="live",clock=int(time.time()*1000));passed.append("trust-kind")
    run(fixture(),"live-fake-clock","live-clock-not-current",trust="live",clock=1);passed.append("live-fake-clock")
    a=fixture(); second=copy.deepcopy(a[0]["nodes"][0]);second["id"]="2";a[0]["nodes"].append(second)
    a[0]["topological_order"]=["1","2"];a[0]["levels"]=[["1"],["2"]]
    a[0]["edges"]=[dict(from_node="1",from_port="result",to_node="2",to_port="samples",kind="data",source_type="STRING",target_type="STRING",validation="verified")]
    run(a,"typed-edge");passed.append("typed-edge")
    for name,field,val,reason in [("edge-port","to_port","nope","invalid-ir-edge-port"),("edge-type","source_type","FLOAT","ir-edge-type-or-duplicate"),("edge-reverse","from_node","2","invalid-ir-edge-or-cycle")]:
     b=copy.deepcopy(a);b[0]["edges"][0][field]=val;run(b,name,reason);passed.append(name)
    b=copy.deepcopy(a);b[0]["edges"].append(copy.deepcopy(b[0]["edges"][0]));run(b,"edge-duplicate","ir-edge-type-or-duplicate");passed.append("edge-duplicate")
    for kind in ("IXPipeline","SaveVideo","SaveImage"):
        a=fixture();a[0]["nodes"][0]["kind"]=kind;a[1]["allowed_compute_kinds"]=[kind]
        run(a,"mislabeled-known-effect-"+kind,"unknown-or-external-effect");passed.append("mislabeled-known-effect-"+kind)
    print(f"{len(passed)} CLI oracle cases PASS; all positive cases explicitly synthetic")
    for i,s in enumerate(passed,1): print(f"{i:02d} PASS {s}")
