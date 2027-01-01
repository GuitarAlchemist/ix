#!/usr/bin/env python3
"""Matched dynamic DAG developer-cycle timing, project-cache cold and warm."""
import argparse,hashlib,json,os,pathlib,shutil,statistics,subprocess,tempfile,time

p=argparse.ArgumentParser()
p.add_argument("blood",type=pathlib.Path)
p.add_argument("--blood-only",action="store_true",help="local smoke only; never comparative")
p.add_argument("--repeats",type=int,default=3)
a=p.parse_args()
assert 1<=a.repeats<=3
root=pathlib.Path(__file__).resolve().parent
B=a.blood.resolve()
assert hashlib.sha256(B.read_bytes()).hexdigest()=="1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"
cargo=shutil.which("cargo")
if not a.blood_only: assert cargo
blood_edit='''

pub fn is_empty(g: Graph) -> bool { node_count(g) == 0 }
test "developer edit empty helper" {
    let g = initial()
    assert is_empty(g)
    assert add_node(mut g,"new") == ok()
    assert !is_empty(g)
}
'''
rust_impl_edit='''

impl Graph {
    pub fn is_empty(&self)->bool { self.node_count()==0 }
}
'''
rust_test_edit='''

#[cfg(test)]
#[test]
fn developer_edit_empty_helper(){
    let mut g=Graph::new();
    assert!(g.is_empty());
    assert_eq!(g.add_node("new"),outcome(0,"",""));
    assert!(!g.is_empty());
}
'''
samples=[]
for rep in range(a.repeats):
    with tempfile.TemporaryDirectory(prefix="ix-dag-devloop-") as temp:
        d=pathlib.Path(temp)
        shutil.copytree(root/"blood",d/"blood")
        shutil.copytree(root/"rust",d/"rust")
        for n in ("home","cache","tmp","cargo-home","cargo-target"): (d/n).mkdir()
        benv={"PATH":"/usr/bin:/bin","HOME":str(d/"home"),"XDG_CACHE_HOME":str(d/"cache"),
              "TMPDIR":str(d/"tmp"),"BLOOD_TEST_CC":"clang"}
        # Existing rustup SDK paths only, no repo/credential env. No dependency packages.
        renv={"PATH":os.environ["PATH"],"HOME":os.environ.get("HOME",""),
              "CARGO_HOME":str(d/"cargo-home"),"CARGO_TARGET_DIR":str(d/"cargo-target"),
              "CARGO_NET_OFFLINE":"true","CARGO_INCREMENTAL":"1"}
        if "RUSTUP_HOME" in os.environ: renv["RUSTUP_HOME"]=os.environ["RUSTUP_HOME"]
        def measure(lang,phase,kind,expected):
            if lang=="rust":
                cmd=[cargo,"check","--offline","--tests"] if kind=="check" else [cargo,"test","--offline","--","--test-threads=1"]
                cwd=d/"rust";env=renv
            else:
                cmd=[str(B),"--db",str(d/"db"),"--frozen"]
                env=dict(benv);cwd=d/"blood"
                if kind=="check":cmd+=["check"]
                else:
                    engine=kind.split("-")[1]
                    cmd+=["test","--engine",engine]
                    env["BLOOD_NO_VERDICT_CACHE"]="1" # force actual test execution, retain project/compiler caches
            start=time.perf_counter_ns()
            q=subprocess.run(cmd,cwd=cwd,env=env,capture_output=True,text=True,timeout=120)
            ns=time.perf_counter_ns()-start
            output=q.stdout+"\n"+q.stderr
            if q.returncode!=0: raise RuntimeError(f"{lang}/{phase}/{kind} failed: {output[-3500:]}")
            if kind!="check":
                if lang=="rust":marker=f"test result: ok. {expected} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"
                else:marker=f"picked={expected} executed={expected} passed={expected} failed=0 skipped=0 refused=0"
                assert marker in output,f"missing actual test verdict: {lang}/{phase}/{kind}"
            samples.append({"repeat":rep,"language":lang,"phase":phase,"kind":kind,"wall_ns":ns,"tests":expected if kind!="check" else None})
        langs=["blood"] if a.blood_only else (["rust","blood"] if rep%2==0 else ["blood","rust"])
        def checks(phase):
            for lang in langs:measure(lang,phase,"check",None)
        def tests(phase,n):
            for lang in langs:
                if lang=="rust":measure(lang,phase,"test",n)
                else:
                    measure(lang,phase,"test-vm",n)
                    if not a.blood_only:measure(lang,phase,"test-native",n)
        checks("cold-project")
        checks("unchanged-warm")
        tests("first-test-build",3)
        modifications=[(d/"blood"/"main.blood",blood_edit),(d/"rust"/"matched.rs",rust_impl_edit),(d/"rust"/"lib.rs",rust_test_edit)]
        old={f:f.read_bytes() for f,_ in modifications}
        for f,addition in modifications:f.write_bytes(old[f]+addition.encode())
        checks("safe-edit-warm")
        tests("safe-edit-warm",4)
        for f,content in old.items():f.write_bytes(content)
        checks("restore-warm")
        tests("restore-warm",3)
        for f,content in old.items():assert f.read_bytes()==content
summary={}
for row in samples:
    k="/".join((row["language"],row["phase"],row["kind"]))
    summary.setdefault(k,[]).append(row["wall_ns"])
summary={k:{"median_ns":statistics.median(v),"samples_ns":v} for k,v in summary.items()}
print(json.dumps({"schema":"ix-dag-developer-loop/v1","blood_only":a.blood_only,"repeats":a.repeats,"summary":summary,"samples":samples,
    "limitations":"cold project cache, not SDK install; same dynamic contract and fixtures; check and test are different compiler workloads; first test build follows check, native follows VM; actual tests forced, Cargo incremental enabled; wall includes startup; no whole-IX or agent/model throughput claim"},indent=2))
