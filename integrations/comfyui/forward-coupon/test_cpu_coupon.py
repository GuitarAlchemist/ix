"""Synthetic read-only CPU receipt tests. No actual ComfyUI process or model."""
import copy,hashlib,json,math,os,pathlib,subprocess,tempfile,unittest
P=pathlib.Path(__file__).parent
B=pathlib.Path(os.environ.get('IX_FORWARD_BIN',str(P/'target/debug/ix-comfy-forward-coupon')))
enc=lambda x:json.dumps(x,sort_keys=True,separators=(',',':')).encode()
sha=lambda b:hashlib.sha256(b).hexdigest()
digest=lambda x:sha(enc(x))
PROMPT='11111111-1111-4111-8111-111111111111'
CLIENT='22222222-2222-4222-8222-222222222222'
MCP='a'*64
def fixture():
 graph={'1':{'class_type':'IXPipeline','inputs':{'samples_json':'[1,2,3,4]'}}}
 catalog={'IXPipeline':{'input':{'required':{'samples_json':['STRING',{'default':'[1, 2, 3, 4]','multiline':True}]}},'output':['STRING','STRING'],'output_name':['results_json','receipt_json'],'output_node':True,'category':'IX/analysis'}}
 stats={'system':{'comfyui_version':'0.50.0','pytorch_version':'1.0+cpu','argv':['main.py','--cpu','--listen','127.0.0.1','--port','8188','--disable-all-custom-nodes','--whitelist-custom-nodes','ix_comfyui','--offline']},'devices':[{'type':'cpu'}]}
 result={'samples':{'count':4,'mean':2.5,'median':2.5,'variance':1.25,'std_dev':math.sqrt(1.25),'min':1.0,'max':4.0},'spread':{'metric':'euclidean','distance':math.sqrt(4.5)}}
 spec={'steps':[{'arguments':{'data':[1,2,3,4]},'id':'samples','tool':'ix_stats'},{'arguments':{'a':['$samples.min','$samples.max'],'b':['$samples.mean','$samples.mean'],'metric':'euclidean'},'depends_on':['samples'],'id':'spread','tool':'ix_distance'}]}
 ic={'fixture':True};iv={'fixture':True,'status':'valid'}
 run={'execution_order':['samples','spread'],'cache_hits':[],'cache_keys':{'samples':None,'spread':None},'lineage':{'samples':{'tool':'ix_stats','depends_on':[]},'spread':{'tool':'ix_distance','depends_on':['samples']}},'results':result}
 receipt={'schema':'ix-comfyui-pipeline/v1','pipeline_id':'stats-spread-v1','ix_mcp_sha256':MCP,'spec':spec,'spec_sha256':digest(spec),'catalog':ic,'selected_catalog_sha256':digest(ic),'validation':iv,'validation_sha256':digest(iv),'run':run,'run_sha256':digest(run),'runtime_ms':1}
 job={'prompt':[0,PROMPT,graph,{'client_id':CLIENT},['1']],'outputs':{'1':{'text':[enc(result).decode(),enc(receipt).decode()]}},'status':{'completed':True,'status_str':'success','messages':[['execution_start',{'prompt_id':PROMPT,'timestamp':1}],['execution_cached',{'prompt_id':PROMPT,'timestamp':2,'nodes':[]}],['execution_success',{'prompt_id':PROMPT,'timestamp':3}]]}}
 return [graph,catalog,stats,{PROMPT:job}],digest(ic),digest(iv)
class Test(unittest.TestCase):
 def try_fixture(self,mutation=None,ok=True,bad_pin=False):
  xs,ic,iv=fixture()
  if mutation:mutation(xs)
  with tempfile.TemporaryDirectory() as td:
   args=[str(B),'cpu-replay']
   for i,x in enumerate(xs):
    p=pathlib.Path(td)/str(i);b=enc(x);p.write_bytes(b);args.extend([str(p),('0'*64 if i==3 and bad_pin else sha(b))])
   args.extend([MCP,ic,iv,PROMPT,CLIENT])
   z=subprocess.run(args,capture_output=True,timeout=15)
   if ok:
    self.assertEqual(z.returncode,0,z.stderr);v=json.loads(z.stdout)
    self.assertEqual(v['cache_hits'],0);self.assertEqual(v['result']['artifact']['oracle']['status'],'PASS');self.assertFalse(v['result']['execution_authorized'])
   else:self.assertNotEqual(z.returncode,0);self.assertFalse(z.stdout)
 def test_success(self):self.try_fixture()
 def test_hash(self):self.try_fixture(ok=False,bad_pin=True)
 def test_workflow(self):self.try_fixture(lambda x:x[0]['1']['inputs'].__setitem__('samples_json','[1]'),False)
 def test_gpu(self):self.try_fixture(lambda x:x[2]['devices'].append({'type':'cuda'}),False)
 def test_listen(self):self.try_fixture(lambda x:x[2]['system']['argv'].__setitem__(3,'0.0.0.0'),False)
 def test_catalog(self):self.try_fixture(lambda x:x[1]['IXPipeline']['output'].__setitem__(1,'IMAGE'),False)
 def test_client(self):self.try_fixture(lambda x:x[3][PROMPT]['prompt'][3].__setitem__('client_id','other'),False)
 def test_cache(self):self.try_fixture(lambda x:x[3][PROMPT]['status']['messages'][1][1].__setitem__('nodes',['1']),False)
 def test_order(self):self.try_fixture(lambda x:x[3][PROMPT]['status']['messages'][2][1].__setitem__('timestamp',0),False)
 def test_extra_output(self):self.try_fixture(lambda x:x[3][PROMPT]['outputs']['1'].__setitem__('images',[]),False)
 def test_rehashed_false_oracle(self):
  def mut(x):
   text=x[3][PROMPT]['outputs']['1']['text'];r=json.loads(text[1]);r['run']['results']['samples']['mean']=9.0;r['run_sha256']=digest(r['run']);text[:]=[enc(r['run']['results']).decode(),enc(r).decode()]
  self.try_fixture(mut,False)
 def test_no_live_command(self):
  z=subprocess.run([str(B),'live'],capture_output=True,timeout=3);self.assertNotEqual(z.returncode,0)
if __name__=='__main__':unittest.main()
