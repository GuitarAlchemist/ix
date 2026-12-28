#!/usr/bin/env python3
"""Optional matched bitset hot-loop benchmark after Rust/Blood correctness gates."""
import argparse, hashlib, json, os, pathlib, shutil, statistics, subprocess, tempfile, time

p=argparse.ArgumentParser()
p.add_argument("source",type=pathlib.Path)
p.add_argument("blood",type=pathlib.Path)
args=p.parse_args()
root=pathlib.Path(__file__).resolve().parent
blood=args.blood.resolve()
assert hashlib.sha256(blood.read_bytes()).hexdigest()=="1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"
rustc=shutil.which("rustc")
assert rustc
reps=1000
one_checksum=40755

def measured(cmd, cwd, env=None, rss_file=None, timeout=90):
    timer=pathlib.Path("/usr/bin/time")
    base=[str(x) for x in cmd]
    if timer.is_file() and rss_file is not None:
        base=[str(timer),"-f","%M","-o",str(rss_file),*base]
    start=time.perf_counter_ns()
    r=subprocess.run(base,cwd=cwd,env=env,text=True,capture_output=True,timeout=timeout)
    wall=time.perf_counter_ns()-start
    if r.returncode!=0: raise RuntimeError(f"command failed: {r.stderr[-2000:]}")
    rss=int(rss_file.read_text().strip()) if rss_file is not None and rss_file.exists() else None
    return r.stdout.strip(),wall,rss

with tempfile.TemporaryDirectory(prefix="ix-dag-bench-") as temp:
    d=pathlib.Path(temp);(d/"reference").mkdir();(d/"blood").mkdir()
    for name in ("transitions.csv","topological.csv"): shutil.copyfile(root/name,d/name)
    shutil.copyfile(root/"reference"/"harness.rs",d/"reference"/"harness.rs")
    subprocess.run(["python3","-B",str(root/"prepare-reference.py"),str(args.source.resolve()),str(d/"reference"/"dag.rs")],check=True)
    for f in (root/"blood").glob("*.blood"): shutil.copyfile(f,d/"blood"/f.name)
    for name in ("home","cache","tmp"): (d/name).mkdir()
    env={"PATH":"/usr/bin:/bin","HOME":str(d/"home"),"XDG_CACHE_HOME":str(d/"cache"),"TMPDIR":str(d/"tmp"),"BLOOD_CPU":"x86-64-v3","BLOOD_TEST_CC":"clang","BLOOD_OBJ_CACHE":"0"}
    executables={"rust":d/"rust-bitset","blood":d/"blood-bitset"}
    rcmd=[rustc,"--edition=2021","-O","-C","overflow-checks=yes","-C","target-cpu=x86-64-v3",d/"reference"/"harness.rs","-o",executables["rust"]]
    bcmd=[blood,"--db",d/"db","--frozen","build","--release","-o",executables["blood"]]
    _,rw,rr=measured(rcmd,d,rss_file=d/"rust-build-rss")
    _,bw,br=measured(bcmd,d/"blood",env,rss_file=d/"blood-build-rss")
    samples={name:{"zero":[],"hot":[]} for name in executables}
    for rep in range(6):
        for lang in (("rust","blood") if rep%2==0 else ("blood","rust")):
            for n,label in ((0,"zero"),(reps,"hot")):
                out,wall,rss=measured([executables[lang],str(n)],d,rss_file=d/f"{lang}-{label}-{rep}-rss",timeout=20)
                fields=out.split()
                assert len(fields)==2 and all(x.isdecimal() for x in fields),f"unexpected output for {lang}"
                checksum,inner_ns=map(int,fields)
                assert checksum==one_checksum*n,f"wrong checksum for {lang}: {checksum}"
                samples[lang][label].append({"inner_ns":inner_ns,"wall_ns":wall,"max_rss_kib":rss})
    summary={}
    for lang,cw,cr in (("rust",rw,rr),("blood",bw,br)):
        hot=samples[lang]["hot"];zero=samples[lang]["zero"]
        summary[lang]={"compile_wall_ns":cw,"compile_max_rss_kib":cr,
            "binary_bytes":executables[lang].stat().st_size,
            "hot_inner_median_ns":statistics.median(x["inner_ns"] for x in hot),
            "zero_process_wall_median_ns":statistics.median(x["wall_ns"] for x in zero),
            "hot_process_wall_median_ns":statistics.median(x["wall_ns"] for x in hot),
            "hot_max_rss_kib":[x["max_rss_kib"] for x in hot]}
    print(json.dumps({"schema":"ix-dag-matched-bitset-bench/v1","reps":reps,"cases_per_rep":550,
        "checksum":one_checksum*reps,"samples":samples,"summary":summary,
        "note":"same bounded bitset algorithms and fixture; not language-wide or production Rust DAG performance"},indent=2))
