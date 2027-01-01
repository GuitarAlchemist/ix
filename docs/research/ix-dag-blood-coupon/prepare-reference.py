#!/usr/bin/env python3
"""Prepare exact IX DAG source for direct rustc, removing derive-only thiserror metadata."""
import argparse, hashlib, pathlib, re

p=argparse.ArgumentParser()
p.add_argument("source",type=pathlib.Path)
p.add_argument("destination",type=pathlib.Path)
a=p.parse_args()
b=a.source.read_bytes()
assert hashlib.sha256(b).hexdigest()=="b2bf8462f9a266bd32de0555b3c5dd7abea68cd704a5ad538e136fd53cd745e5"
assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()=="9b1c3fa073afe0b29240634c3f1ba5f54824c9d6"
text=b.decode("utf-8")
assert text.count("#[derive(Debug, thiserror::Error)]")==1
out=text.replace("#[derive(Debug, thiserror::Error)]","#[derive(Debug)]")
out,n=re.subn(r'^    #\[error\(".*"\)\]\n','',out,flags=re.M)
assert n==4
# Only derived Display / Error traits removed. No type, method body, or original test changed.
a.destination.write_text(out,encoding="utf-8")
print("prepared pinned Rust source:",hashlib.sha256(out.encode()).hexdigest())
