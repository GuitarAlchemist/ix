#!/usr/bin/env python3
import os,hashlib,json,pathlib,subprocess,tempfile,copy
P=pathlib.Path(__file__).resolve().parents[1]
B=pathlib.Path(os.environ.get('IX_IR_BIN',str(P/'target/debug/ix-graph-ir')))
IMPORTER=pathlib.Path(os.environ.get('IX_IMPORTER_BIN',str(P/'target/debug/ix-comfy-importer')))
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def validate(x):
 v=copy.deepcopy(x);d=v.pop('canonical_sha256');assert sha(enc(v))==d
 assert x['schema']=='ix.graph.ir.v1' and x['execution_authorized'] is False
 assert len(x['nodes'])==len(x['topological_order'])
 n={v['id']:v for v in x['nodes']}
 for e in x['edges']:
  assert e['from_node'] in n and e['to_node'] in n
  if e['kind']=='data':
   assert any(p['name']==e['from_port'] and p['type']==e['source_type'] for p in n[e['from_node']]['outputs'])
   assert any(p['name']==e['to_port'] and p['type']==e['target_type'] for p in n[e['to_node']]['inputs'])
 return x
n=0
def run(mode,data,good=True,check=None,extra=None,mut=None):
 global n
 with tempfile.TemporaryDirectory() as q:
  q=pathlib.Path(q);fn=q/'input';fn.write_bytes(data)
  a=[str(B),mode,str(q),'input',sha(data)]+(extra or [])
  if mut:mut(q,a)
  p=subprocess.run(a,capture_output=True,timeout=20)
  assert (p.returncode==0)==good,(p.returncode,p.stderr.decode())
  if good:
   v=validate(json.loads(p.stdout))
   if check:check(v)
  else:assert not p.stdout.strip()
  n+=1;print('PASS',n)
def y(s,**kw):return run('ix-yaml',s.encode(),**kw)
base='version: "1"\nstages:\n  a:\n    skill: stats\n    args: {data: [1, 2, 3]}\n'
def equals(a,b):assert a==b,(a,b)
y(base,check=lambda x:equals((x['nodes'][0]['kind'],x['nodes'][0]['effect']),('stats','compute')))
y(base.replace('stats','not.a.skill'),good=False)
y(base.replace('stats','stats\n    extra: 1'),good=False)
y(base.replace('stats','stats\n    deps: [absent]'),good=False)
y(base.replace('stats','stats\n    deps: [a]'),good=False)
y(base.replace('stats','stats\n    deps: [b]')+'  b:\n    skill: stats\n    deps: [a]\n    args: {data: [1]}\n',good=False)
y(base.replace('[1, 2, 3]','"not array"'),good=False)
y(base.replace('[1, 2, 3]','[1, "not number"]'),good=False)
y(base.replace('data: [1, 2, 3]','typo: [1]'),good=False)
y(base.replace('data: [1, 2, 3]','data: {from: missing}'),good=False)
y(base.replace('data: [1, 2, 3]','data: {param: missing}'),good=False)
y('params: {p: null}\n'+base.replace('data: [1, 2, 3]','data: {param: p}'),check=lambda x:equals(x['provenance']['status'],'partial'))
y('params: {p: [1,2]}\n'+base.replace('data: [1, 2, 3]','data: {param: p}'))
y(base.replace('data: [1, 2, 3]','data: &x [1,2]'),good=False)
y(base.replace('data: [1, 2, 3]','data: *x'),good=False)
y(base.replace('data: [1, 2, 3]','data: !!str value'),good=False)
y(base.replace('data: [1, 2, 3]','data: [1], data: [2]'),good=False)
y(base+'  a:\n    skill: stats\n    args: {data: [4]}\n',good=False)
y(base.replace('version: "1"','version: "2"'),good=False)
y(base+'---\nstages: {}\n',good=False)
y(base.replace('data: [1, 2, 3]','data: '+('['*40)+'1'+(']'*40)),good=False)
y(base.replace('data: [1, 2, 3]','data: <<'),good=False)
y(base,good=False,mut=lambda q,a:a.__setitem__(4,'0'*64))
y(base,good=False,mut=lambda q,a:a.__setitem__(3,'../input'))
def link(q,a):(q/'link').symlink_to(q/'input');a[3]='link'
y(base,good=False,mut=link)
typed='version: "1"\nstages:\n  a:\n    skill: kmeans\n    args: {data: [[1,2],[3,4]], k: 1}\n  b:\n    skill: stats\n    args: {data: {from: a.labels}}\n'
y(typed,check=lambda x:equals(x['edges'][0]['validation'],'verified'))
y(typed.replace('a.labels','a.centroids'),good=False)
y(base+'  b:\n    skill: stats\n    args: {data: {from: a.mean}}\n',check=lambda x:equals(x['edges'][0]['validation'],'unverified-schema'))
for f in ['advanced/chained-spectrum.yaml','pipeline.yaml']:
 y((P.parents[2]/'examples/showcase'/f).read_text())
# Independent raw-vetted generic R03 path: synthetic but exact raw/catalog bytes.
g={'a':{'class_type':'CustomSource','inputs':{'number':1}},'b':{'class_type':'CustomTarget','inputs':{'x':['a',0]}}}
c={'CustomSource':{'input':{'required':{'number':['INT']}},'output':['FLOAT']},'CustomTarget':{'input':{'required':{'x':['FLOAT']}},'output':['STRING']}}
gb,cb=enc(g),enc(c);gp,cp=sha(gb),sha(cb)
with tempfile.TemporaryDirectory() as td:
 td=pathlib.Path(td)
 (td/'g').write_bytes(gb);(td/'c').write_bytes(cb)
 native=subprocess.run([str(IMPORTER),str(td),'g',gp,'c',cp],capture_output=True,timeout=20)
 assert native.returncode==0,native.stderr
 m=json.loads(native.stdout)
def raws(q,a):(q/'g').write_bytes(gb);(q/'c').write_bytes(cb)
run('comfy',enc(m),extra=[gp,cp,'g','c'],mut=raws,check=lambda x:equals((x['nodes'][0]['effect'],x['provenance']['status']),('unknown','partial')))
run('comfy',enc(m),extra=[gp,cp],good=False)
run('comfy',enc(m),extra=['0'*64,cp,'g','c'],mut=raws,good=False)
x=copy.deepcopy(m);x['execution_authorized']=True;run('comfy',enc(x),extra=[gp,cp,'g','c'],mut=raws,good=False)
for mutation in [lambda x:x['nodes'][0].__setitem__('class_type','Fake'),lambda x:x['edges'][0].__setitem__('source_type','IMAGE'),lambda x:x['nodes'][1]['inputs'][0].__setitem__('expected_type','STRING'),lambda x:x['levels'].reverse(),lambda x:x['nodes'][1].__setitem__('effect','compute')]:
 a=copy.deepcopy(m);mutation(a);run('comfy',enc(a),extra=[gp,cp,'g','c'],mut=raws,good=False)
print(f'{n}/{n} entrypoint tests PASS')
