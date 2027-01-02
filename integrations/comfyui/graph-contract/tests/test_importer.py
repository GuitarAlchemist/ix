#!/usr/bin/env python3
import os,copy,hashlib,json,pathlib,subprocess,tempfile
B=pathlib.Path(os.environ.get('IX_IMPORTER_BIN',str(pathlib.Path(__file__).resolve().parents[1]/'target/debug/ix-comfy-importer')))
def enc(v):return json.dumps(v,separators=(',',':')).encode()
def pin(b):return hashlib.sha256(b).hexdigest()
full={'Producer':{'input':{'required':{'n':['INT',{'min':1,'max':9}]}},'output':['FLOAT']},'Consumer':{'input':{'required':{'x':['FLOAT']},'optional':{'label':['STRING']}},'output':['STRING']}}
graph={'a':{'class_type':'Producer','inputs':{'n':3}},'b':{'class_type':'Consumer','inputs':{'x':['a',0],'label':'private-literal-never-emitted'}}}
passed=0
def go(g=graph,c=full,extra=None,good=True,check=None,mutate=None):
 global passed
 with tempfile.TemporaryDirectory() as td:
  td=pathlib.Path(td);gb=g if isinstance(g,bytes) else enc(g);cb=c if isinstance(c,bytes) else enc(c)
  (td/'g.json').write_bytes(gb);(td/'c.json').write_bytes(cb)
  args=[str(B),str(td),'g.json',pin(gb),'c.json',pin(cb)]
  if extra:
   b=enc(extra);(td/'w.json').write_bytes(b);args+=['w.json',pin(b)]
  if mutate:mutate(td,args)
  p=subprocess.run(args,capture_output=True,text=True,timeout=15)
  assert (p.returncode==0)==good,(args,p.stdout,p.stderr)
  if good:
   v=json.loads(p.stdout)
   assert 'private-literal-never-emitted' not in p.stdout
   assert v['execution_authorized'] is False
   assert v['native_ix']['cache_hits']==0
   if check:check(v)
  else:assert not p.stdout.strip()
  passed+=1;print('PASS',passed)
def ch(fn):
 a=copy.deepcopy(graph);fn(a);return a
def cc(fn):
 a=copy.deepcopy(full);fn(a);return a
go(check=lambda x: (x['topological_order']==['a','b'] and x['levels']==[['a'],['b']]) or (_ for _ in ()).throw(AssertionError(x)))
go(g=ch(lambda x:x['b']['inputs'].__setitem__('x',['a',1])),good=False)
go(g=ch(lambda x:x['b']['inputs'].__setitem__('x',['ghost',0])),good=False)
go(g=ch(lambda x:x['b']['inputs'].__setitem__('x',['a',-1])),good=False)
go(g=ch(lambda x:x['b']['inputs'].__setitem__('x',['a','0'])),good=False)
go(g=ch(lambda x:x['b']['inputs'].__setitem__('x',['a',0,1])),good=False)
go(g=ch(lambda x:x['b']['inputs'].__setitem__('new',0)),good=False)
go(g=ch(lambda x:x['b']['inputs'].pop('x')),good=False)
go(g=ch(lambda x:x['a']['inputs'].__setitem__('n',0)),good=False)
go(g=ch(lambda x:x['a']['inputs'].__setitem__('n',1.5)),good=False)
go(g=ch(lambda x:x['a']['inputs'].__setitem__('n',True)),good=False)
go(g=ch(lambda x:x['a'].__setitem__('class_type','Ghost')),good=False)
go(g={'nodes':[],'links':[]},good=False)
go(g=b'{"a":{"class_type":"Producer","class_type":"Consumer","inputs":{"n":3}}}',good=False)
go(c=cc(lambda x:x['Consumer']['input']['required'].__setitem__('x',['IMAGE'])),good=False)
go(c=cc(lambda x:x['Consumer']['input']['required'].__setitem__('x',['*'])),check=lambda x: (_ for _ in ()).throw(AssertionError(x)) if x['edges'][0]['validation']!='unverified-polymorphic' else None)
go(g={'a':{'class_type':'C','inputs':{'x':['b',0]}},'b':{'class_type':'C','inputs':{'x':['a',0]}}},c={'C':{'input':{'required':{'x':['INT']}},'output':['INT']}},good=False)
go(g={str(i):{'class_type':'Producer','inputs':{'n':3}} for i in range(257)},good=False)
go(g=ch(lambda x:x['b']['inputs'].__setitem__('label',{'nested':'value'})),good=False)
go(mutate=lambda t,a:a.__setitem__(3,'0'*64),good=False)
go(mutate=lambda t,a:a.__setitem__(2,'../g.json'),good=False)
go(mutate=lambda t,a:a.__setitem__(2,'http://localhost/a'),good=False)
def symlink(t,a): (t/'s').symlink_to(t/'g.json');a[2]='s'
go(mutate=symlink,good=False)
go(extra={'schema':'unknown','workflow_sha256':pin(enc(graph))},good=False)
go(c=[{'class':'Producer','node':'a','inputs':1,'outputs':['FLOAT']}],good=False)
def check_equal(actual,expected):
 assert actual==expected,(actual,expected)
tw={'schema':'ix.comfy.node-timing-trace.v1','source':'caller-pinned-local-instrumentation','workflow_sha256':pin(enc(graph)),'nodes':{'a':{'started_ms':100,'finished_ms':120},'b':{'started_ms':125,'finished_ms':130}}}
go(extra=tw,check=lambda x:check_equal((x['cost']['status'],x['cost']['critical_path_ms'],x['cost']['critical_path']),('measured',25,['a','b'])))
q=copy.deepcopy(tw);q['nodes'].pop('b');go(extra=q,check=lambda x:check_equal((x['cost']['status'],x['nodes'][0]['measurement']['duration_ms']),('unmeasured',20)))
q=copy.deepcopy(tw);q['nodes']['b']['started_ms']=110;go(extra=q,good=False)
q=copy.deepcopy(tw);q['nodes']['ghost']={'started_ms':140,'finished_ms':150};go(extra=q,good=False)
q=copy.deepcopy(tw);q['workflow_sha256']='0'*64;go(extra=q,good=False)
q=copy.deepcopy(tw);q['nodes']['a']['finished_ms']=99;go(extra=q,good=False)
fork=copy.deepcopy(graph);fork['c']={'class_type':'Producer','inputs':{'n':4}};fork['d']={'class_type':'Consumer','inputs':{'x':['c',0]}}
q=copy.deepcopy(tw);q['workflow_sha256']=pin(enc(fork));q['nodes'].update({'c':{'started_ms':100,'finished_ms':130},'d':{'started_ms':140,'finished_ms':150}})
go(g=fork,extra=q,check=lambda x:check_equal((x['cost']['critical_path_ms'],x['cost']['critical_path']),(40,['c','d'])))
dyn={'Node':{'input':{'required':{'format':['COMFY_DYNAMICCOMBO_V3',{'options':[{'key':'simple','inputs':{'required':{}}},{'key':'complex','inputs':{'required':{'codec':['COMFY_DYNAMICCOMBO_V3',{'options':[{'key':'auto','inputs':{'required':{}}},{'key':'manual','inputs':{'required':{'n':['INT',{'min':1,'max':9}]}}}]}]}}}]}]},'optional':{'codec':['COMFY_DYNAMICCOMBO_V3',{'hidden':True,'options':[]}]}},'output':['STRING']}}
def dg(inputs):return {'x':{'class_type':'Node','inputs':inputs}}
go(g=dg({'format':'complex','codec':'manual','n':2}),c=dyn)
go(g=dg({'format':'simple','codec':'manual','n':2}),c=dyn,good=False)
go(g=dg({'format':'complex','codec':'manual'}),c=dyn,good=False)
go(g=dg({'format':'complex','codec':'not-defined'}),c=dyn,good=False)
go(g=dg({'format':'complex','codec':'auto','n':2}),c=dyn,good=False)
go(g=dg({'format':'nonsense'}),c=dyn,good=False)
partial={'schema':'ix.comfy.output-types-only.v1','classes':[{'class':'Producer','outputs':['FLOAT']},{'class':'Consumer','outputs':['STRING']}]}
go(c=partial,check=lambda x:check_equal((x['provenance']['status'],x['edges'][0]['validation']),('partial','unverified-target-port')))
span={'schema':'ix.comfy.workflow-span.v1','source':'caller-pinned-local-instrumentation','workflow_sha256':pin(enc(graph)),'workflow_execution_ms':500}
go(extra=span,check=lambda x:check_equal((x['observations']['workflow_execution_ms'],x['cost']['critical_path_ms']),(500,None)))
print(f'{passed}/{passed} entrypoint tests PASS')
