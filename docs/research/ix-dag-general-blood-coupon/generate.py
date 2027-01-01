#!/usr/bin/env python3
"""Deterministic synthetic dynamic DAG operation corpus; independent set/heap oracle."""
import heapq,json,pathlib,random
P=pathlib.Path(__file__).resolve().parent
special=["","é","é","α","𐍈","猫","É","a/b","space name"]
class Oracle:
    def __init__(self): self.ids=[];self.edges=set()
    def path(self,a,b):
        if a==b:return True
        visited={a};stack=[a]
        while stack:
            x=stack.pop()
            for s,t in self.edges:
                if s==x:
                    if t==b:return True
                    if t not in visited:visited.add(t);stack.append(t)
        return False
    def node(self,a):
        if a in self.ids:return [1,a,""]
        self.ids.append(a);return [0,"",""]
    def edge(self,a,b):
        if a==b:return [4,a,""]
        if a not in self.ids:return [2,a,""]
        if b not in self.ids:return [2,b,""]
        if self.path(b,a):return [3,a,b]
        self.edges.add((a,b));return [0,"",""]
    def topo(self):
        rank={n:i for i,n in enumerate(self.ids)}
        incoming={n:0 for n in self.ids}
        for _,b in self.edges:incoming[b]+=1
        q=[rank[n] for n in self.ids if incoming[n]==0];heapq.heapify(q)
        out=[]
        while q:
            x=self.ids[heapq.heappop(q)];out.append(x)
            for a,b in self.edges:
                if a==x:
                    incoming[b]-=1
                    if incoming[b]==0:heapq.heappush(q,rank[b])
        return out
def snapshot(o):
    return {"op":"topo","out":o.topo(),"ids":list(o.ids),"adj":[[a,b] for a in o.ids for b in o.ids if (a,b) in o.edges]}
def scenario(n,seed):
    r=random.Random(seed);o=Oracle();rows=[]
    ids=[special[i] if i<len(special) else f"node-{i}" for i in range(n)]
    r.shuffle(ids)
    def add_node(a):
        rows.append({"op":"node","a":a,"out":o.node(a),"nodes":len(o.ids),"edges":len(o.edges)})
    def add_edge(a,b):
        rows.append({"op":"edge","a":a,"b":b,"out":o.edge(a,b),"nodes":len(o.ids),"edges":len(o.edges)})
    def path(a,b):
        rows.append({"op":"path","a":a,"b":b,"out":o.path(a,b)})
    def topo():rows.append(snapshot(o))
    topo()
    for i in ids:add_node(i)
    if ids:
        add_node(ids[0]);add_node(ids[-1])
    topo()
    pool=ids+["unknown-a","unknown-b"]
    for i in range(70):
        a,b=r.choice(pool),r.choice(pool)
        if i%4==0:path(a,b)
        else:add_edge(a,b)
        if i%13==0:topo()
    topo()
    return rows
cases=[scenario(n,9227+n) for n in (0,8,32)]
def chain(n):
    o=Oracle();rows=[]
    # Use a much larger than bitset graph with a chain, then rejected close/duplicate.
    ids=[f"chain-{i}" for i in range(n)]
    for a in ids:rows.append({"op":"node","a":a,"out":o.node(a),"nodes":len(o.ids),"edges":len(o.edges)})
    for a,b in zip(ids,ids[1:]):rows.append({"op":"edge","a":a,"b":b,"out":o.edge(a,b),"nodes":len(o.ids),"edges":len(o.edges)})
    for a,b in [(ids[0],ids[-1]),(ids[-1],ids[0]),(ids[33],ids[33]),("unknown","unknown")]:rows.append({"op":"path","a":a,"b":b,"out":o.path(a,b)})
    for a,b in [(ids[-1],ids[0]),(ids[0],ids[1])]:rows.append({"op":"edge","a":a,"b":b,"out":o.edge(a,b),"nodes":len(o.ids),"edges":len(o.edges)})
    rows.append(snapshot(o))
    return rows
cases.append(chain(130))
(P/"fixtures.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def lit(x):return json.dumps(x,ensure_ascii=False)
def bl(x):return lit(x).replace("$","$$")
def bv(x):return "["+",".join(bl(a) for a in x)+"]"
def rv(x):return "vec!["+",".join(lit(a)+".to_string()" for a in x)+"]" if x else "Vec::<String>::new()"
blood=["namespace model","","test \"generated dynamic DAG operation corpus\" {"]
rust=["// Generated from fixtures.json; common exact reference/matched projection test.","pub fn generated<P: Probe>() {"]
for i,rows in enumerate(cases):
    blood.append(f"    let g{i} = initial()")
    rust.append(f"    let mut g{i}=P::new();")
    for row in rows:
        op=row["op"];g=f"g{i}";want=row["out"]
        if op in ("node","edge"):
            a=bl(row["a"]);ra=lit(row["a"])
            args=f"{a}"+(","+bl(row["b"]) if op=="edge" else "")
            rargs=f"{ra}"+(","+lit(row["b"]) if op=="edge" else "")
            code,one,two=want
            blood.append(f"    assert add_{op}(mut {g},{args}) == issue({code},{bl(one)},{bl(two)})")
            rust.append(f"    assert_eq!({g}.add_{op}({rargs}), outcome({code},{lit(one)},{lit(two)}));")
            blood.append(f"    assert node_count({g}) == {row['nodes']} && edge_count({g}) == {row['edges']}")
            rust.append(f"    assert_eq!(({g}.node_count(),{g}.edge_count()),({row['nodes']},{row['edges']}));")
        elif op=="path":
            blood.append(f"    assert has_path({g},{bl(row['a'])},{bl(row['b'])}) == {str(want).lower()}")
            rust.append(f"    assert_eq!({g}.has_path({lit(row['a'])},{lit(row['b'])}),{str(want).lower()});")
        else:
            blood.append(f"    assert topological_sort({g}) == {bv(want)}")
            rust.append(f"    assert_eq!({g}.topological_sort(),{rv(want)});")
            blood.append(f"    assert node_ids({g}) == {bv(row['ids'])}")
            rust.append(f"    assert_eq!({g}.node_ids(),{rv(row['ids'])});")
            ba="["+",".join("("+bl(a)+","+bl(b)+")" for a,b in row["adj"])+"]"
            ra="vec!["+",".join("("+lit(a)+".to_string(),"+lit(b)+".to_string())" for a,b in row["adj"])+"]" if row["adj"] else "Vec::<(String,String)>::new()"
            blood.append(f"    assert edge_snapshot({g}) == {ba}")
            rust.append(f"    assert_eq!({g}.edge_snapshot(),{ra});")
blood.append("}");rust.append("}")
(P/"blood/generated_tests.blood").write_text("\n".join(blood)+"\n",encoding="utf-8")
(P/"generated_fixture.rs").write_text("\n".join(rust)+"\n",encoding="utf-8")
print("cases",len(cases),"operations",sum(map(len,cases)),"nodes",sum(x["op"]=="node" for c in cases for x in c),"edges",sum(x["op"]=="edge" for c in cases for x in c),"path",sum(x["op"]=="path" for c in cases for x in c),"topo",sum(x["op"]=="topo" for c in cases for x in c))
