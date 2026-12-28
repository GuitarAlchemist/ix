#!/usr/bin/env python3
"""Complete finite oracle for exactly three synthetic DAG nodes + unknown id."""
import itertools
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
EDGES = [(a,b) for a in range(3) for b in range(3) if a!=b]
ORDERS = list(itertools.permutations(range(3)))

def edge(mask,a,b):
    return (a,b) in EDGES and bool(mask & (1<<EDGES.index((a,b))))

def valid_orders(mask):
    return [p for p in ORDERS if all(not edge(mask,a,b) or p.index(a)<p.index(b) for a,b in EDGES)]

def path(mask,a,b):
    # Exhaustive simple paths, independent of Rust BFS and Blood closure.
    if a == b: return True
    if a>=3 or b>=3: return False
    return edge(mask,a,b) or any(edge(mask,a,c) and edge(mask,c,b) for c in range(3) if c not in (a,b))

def decision(mask,a,b):
    if a==b: return (1,mask)
    if a>=3: return (2,mask)
    if b>=3: return (3,mask)
    if path(mask,b,a): return (4,mask)
    return (0,mask | (1<<EDGES.index((a,b))))

def topo(mask,order):
    # Enumerate all valid linearizations, pick lexicographically by insertion rank.
    p=min(valid_orders(mask),key=lambda q:tuple(order.index(n) for n in q))
    return p[0]*16+p[1]*4+p[2]

masks=[m for m in range(64) if valid_orders(m)]
assert len(masks)==25
trans=[]; top=[]
for m in masks:
    for a,b in itertools.product(range(4),repeat=2):
        err,n=decision(m,a,b)
        trans.append((m,a,b,err,n,int(path(m,a,b))))
    for oi,order in enumerate(ORDERS):
        top.append((m,oi,topo(m,order)))
assert len(trans)==400 and len(top)==150
(ROOT/"transitions.csv").write_text("\n".join(",".join(map(str,x)) for x in trans)+"\n")
(ROOT/"topological.csv").write_text("\n".join(",".join(map(str,x)) for x in top)+"\n")
# Packed exact same corpus: mask6, from2,to2,err3,nextmask6,path1.
# Topo: mask6, order3, code6.
def pack_t(r):
    m,a,b,e,n,p=r
    return m|(a<<6)|(b<<8)|(e<<10)|(n<<13)|(p<<19)
def pack_o(r):
    m,o,t=r
    return m|(o<<6)|(t<<9)
def values(rows,packer):
    packed=[str(packer(r)) for r in rows]
    return "\n".join("        "+", ".join(packed[i:i+12])+"," for i in range(0,len(packed),12))
src='''namespace model

fn observed_transitions() -> Vec<u64> {
    [
'''+values(trans,pack_t)+'''
    ]
}

fn observed_topological() -> Vec<u64> {
    [
'''+values(top,pack_o)+'''
    ]
}
'''
(ROOT/"blood"/"fixtures.blood").write_text(src)
print(f"PASS masks={len(masks)} transitions={len(trans)} topological={len(top)} permutations={len(ORDERS)}")
