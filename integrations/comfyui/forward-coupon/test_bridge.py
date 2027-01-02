"""Synthetic fixture only: no ComfyUI/GPU, all HTTP loopback. Tests executable."""
import os, concurrent.futures, contextlib, copy, hashlib, http.server, json, pathlib, shutil, subprocess, tempfile, threading, time, unittest
HERE=pathlib.Path(__file__).parent.resolve(); BIN=pathlib.Path(os.environ.get('IX_FORWARD_BIN',str(HERE/'target/debug/ix-comfy-forward-coupon')))
WF=HERE/'fixtures/workflow.json'; BASE=HERE/'fixtures/baseline.json'; TELE=HERE/'fixtures/telemetry.csv'
GRAPH=json.loads(WF.read_text()); CAT=json.loads((HERE/'fixtures/catalog.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Fake:
 def __init__(self,mode='valid',catalog=None):
  self.mode=mode;self.cat=CAT if catalog is None else catalog;self.posts=0;self.history={};outer=self
  class Handler(http.server.BaseHTTPRequestHandler):
   protocol_version='HTTP/1.0'
   def log_message(self,*args):pass
   def reply(self,obj):
    data=json.dumps(obj).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
   def do_GET(self):
    if self.path=='/api/object_info':return self.reply(outer.cat)
    if self.path=='/api/system_stats':return self.reply({'system':{'fixture':outer.mode!='not-fixture','offline':True,'ram_free':40*2**30},'devices':[{'vram_free':(11999 if outer.mode=='low-vram' else 13000)*2**20}]})
    if self.path=='/api/queue':return self.reply({'queue_pending':[['foreign']] if outer.mode=='busy' else [],'queue_running':[]})
    if self.path.startswith('/api/history/'):return self.reply(copy.deepcopy(outer.history))
    self.send_error(404)
   def do_POST(self):
    if self.path!='/api/prompt':return self.send_error(404)
    body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));outer.posts+=1
    pid='fixture-prompt-01'; g=copy.deepcopy(body['prompt'])
    if outer.mode=='wrong-history-graph':g['3']['inputs']['width']=128
    client=body['client_id'] if outer.mode!='wrong-client' else 'wrong-client'
    file='clip.mp4';folder='video'
    if outer.mode=='escape':folder='../outside'
    if outer.mode=='wrong-output':file='other.mp4'
    if outer.mode=='symlink':file='link.mp4'
    if outer.mode=='audio':file='audio.mp4'
    if outer.mode=='wrong-dimensions':file='wide.mp4'
    if outer.mode=='windows-path':folder='video\\nested'
    if outer.mode=='wrong-pid':pid2='different-prompt'
    else:pid2=pid
    status={'status_str':'error','completed':False} if outer.mode=='failed' else {'status_str':'success','completed':True}
    outer.history={pid2:{'prompt':[0,pid2,g,{'client_id':client},['7']],'status':status,'outputs':{'7':{'images':[{'filename':file,'subfolder':folder,'type':'output'}]}}}}
    if outer.mode=='lost-response':self.close_connection=True;return
    if outer.mode=='delayed':time.sleep(0.3)
    self.reply({'prompt_id':pid,'number':0,'node_errors':{}})
  self.server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
 def __enter__(self): self.thread.start();return self
 def __exit__(self,*args):self.server.shutdown();self.server.server_close();self.thread.join()
 @property
 def port(self):return str(self.server.server_address[1])
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.temp=tempfile.TemporaryDirectory();cls.root=pathlib.Path(cls.temp.name);cls.out=cls.root/'outputs';(cls.out/'video').mkdir(parents=True)
  # Sealed static test pattern, not generative output. No audio.
  subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=red:s=64x64:r=25/2:d=2','-frames:v','25','-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(cls.out/'video/clip.mp4')],check=True,timeout=15)
  (cls.out/'video/other.mp4').write_bytes(b'not a movie')
  (cls.out/'video/link.mp4').symlink_to(cls.out/'video/clip.mp4')
  (cls.out/'video/nested').mkdir();shutil.copyfile(cls.out/'video/clip.mp4',cls.out/'video/nested/clip.mp4')
  subprocess.run(['ffmpeg','-v','error','-i',str(cls.out/'video/clip.mp4'),'-f','lavfi','-i','anullsrc=r=8000:cl=mono','-c:v','copy','-t','2','-c:a','aac',str(cls.out/'video/audio.mp4')],check=True,timeout=15)
  subprocess.run(['ffmpeg','-v','error','-i',str(cls.out/'video/clip.mp4'),'-vf','scale=128:64','-c:v','libx264','-threads','1',str(cls.out/'video/wide.mp4')],check=True,timeout=15)
 @classmethod
 def tearDownClass(cls): cls.temp.cleanup()
 def setup_case(self):
  d=self.root/self._testMethodName;d.mkdir();return d
 def run_bridge(self,fake,state,wf=WF,hashval=None,tele=TELE,base=BASE):
  return subprocess.run([str(BIN),'fixture',str(wf),hashval or sha(wf),str(state),str(self.out),fake.port,'fixture-r01',str(tele),str(base)],capture_output=True,text=True,timeout=25)
 def ok(self,r):
  self.assertEqual(r.returncode,0,r.stderr);v=json.loads(r.stdout);self.assertEqual(v['ix_runtime'],'ix-pipeline native Rust');self.assertEqual(v['nodes_executed'],7);self.assertEqual(v['cache_hits'],0);self.assertEqual(v['result']['artifact']['frames'],25);self.assertEqual(v['result']['artifact']['audio_streams'],0);self.assertEqual(v['result']['artifact']['sha256'],sha(self.out/'video/clip.mp4'));self.assertEqual(v['result']['telemetry']['storage_read_delta_bytes'],300);return v
 def bad(self,r,msg=None):
  self.assertNotEqual(r.returncode,0,r.stdout);self.assertEqual(r.stdout,'')
  if msg:self.assertIn(msg,r.stderr)
 def test_success_and_resume(self):
  state=self.setup_case()
  with Fake() as f:
   v=self.ok(self.run_bridge(f,state));self.assertEqual(v['result']['mode'],'fixture-only')
   self.ok(self.run_bridge(f,state));self.assertEqual(f.posts,1)
 def test_ambiguous_no_resubmit(self):
  state=self.setup_case()
  with Fake('lost-response') as f:
   self.bad(self.run_bridge(f,state));self.assertTrue((state/'intent.json').exists());self.assertFalse((state/'response.json').exists())
   self.bad(self.run_bridge(f,state),'AMBIGUOUS');self.assertEqual(f.posts,1)
 def test_low_vram(self):
  state=self.setup_case()
  with Fake('low-vram') as f:self.bad(self.run_bridge(f,state),'guard');self.assertEqual(f.posts,0)
 def test_busy(self):
  state=self.setup_case()
  with Fake('busy') as f:self.bad(self.run_bridge(f,state),'guard');self.assertEqual(f.posts,0)
 def test_real_server_refused(self):
  state=self.setup_case()
  with Fake('not-fixture') as f:self.bad(self.run_bridge(f,state),'guard');self.assertEqual(f.posts,0)
 def test_sha(self):
  state=self.setup_case()
  with Fake() as f:self.bad(self.run_bridge(f,state,hashval='0'*64),'sha256 mismatch');self.assertEqual(f.posts,0)
 def mutate_graph(self,key,mutate,reason):
  state=self.setup_case();g=copy.deepcopy(GRAPH);mutate(g);wf=state/'mutated.json';wf.write_text(json.dumps(g));with_fake=Fake()
  with with_fake as f:self.bad(self.run_bridge(f,state,wf),reason);self.assertEqual(f.posts,0)
 def test_class(self):self.mutate_graph('class',lambda g:g['1'].update(class_type='ExternalEffect'),'non-allowlisted')
 def test_cycle(self):self.mutate_graph('cycle',lambda g:g['1']['inputs'].update(model=['7',0]),'cycle')
 def test_bad_slot(self):self.mutate_graph('slot',lambda g:g['4']['inputs'].update(model=['1',9]),'slot')
 def test_enum(self):self.mutate_graph('enum',lambda g:g['1']['inputs'].update(model='wrong'),'enum mismatch')
 def test_type(self):self.mutate_graph('type',lambda g:g['4']['inputs'].update(model=['2',0]),'disconnected nodes')
 def history_case(self,mode,reason):
  state=self.setup_case()
  with Fake(mode) as f:
   self.bad(self.run_bridge(f,state),reason);self.bad(self.run_bridge(f,state),reason);self.assertEqual(f.posts,1)
 def test_wrong_history_graph(self):self.history_case('wrong-history-graph','history graph/client/id mismatch')
 def test_wrong_client(self):self.history_case('wrong-client','history graph/client/id mismatch')
 def test_wrong_pid(self):self.history_case('wrong-pid','history key mismatch')
 def test_history_failure(self):self.history_case('failed','history not successful')
 def test_escape(self):self.history_case('escape','unsafe subfolder')
 def test_symlink(self):self.history_case('symlink','artifact symlink')
 def test_corrupt(self):self.history_case('wrong-output','MP4 container signature')
 def test_concurrent_one_post(self):
  state=self.setup_case()
  with Fake('delayed') as f:
   with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(lambda _:self.run_bridge(f,state),range(2)))
   self.assertEqual(f.posts,1);self.assertTrue(any(r.returncode==0 for r in results))
   self.ok(self.run_bridge(f,state));self.assertEqual(f.posts,1)
 def test_changed_history(self):
  state=self.setup_case()
  with Fake() as f:
   self.ok(self.run_bridge(f,state));f.history['fixture-prompt-01']['extra_mutation']='unexpected'
   self.bad(self.run_bridge(f,state),'recorded history changed');self.assertEqual(f.posts,1)
 def test_audio_stream(self):self.history_case('audio','no audio')
 def test_wrong_dimensions(self):self.history_case('wrong-dimensions','artifact shape mismatch')
 def test_windows_path(self):
  state=self.setup_case()
  with Fake('windows-path') as f:self.ok(self.run_bridge(f,state));self.assertEqual(f.posts,1)
 def test_replay(self):
  state=self.setup_case()
  with Fake() as f:
   self.ok(self.run_bridge(f,state));hist=state/'history.json';self.assertEqual(json.loads(hist.read_text()),f.history)
   r=subprocess.run([str(BIN),'replay',str(WF),sha(WF),str(state/'response.json'),str(hist),str(BASE),str(self.out),str(TELE)],capture_output=True,text=True,timeout=25)
   v=self.ok(r);self.assertEqual(v['result']['mode'],'recorded-read-only');self.assertEqual(v['result']['history_sha256'],sha(hist));self.assertEqual(f.posts,1)
 def test_replay_bad_telemetry(self):
  state=self.setup_case()
  with Fake() as f:
   self.ok(self.run_bridge(f,state));hist=state/'history.json';self.assertEqual(json.loads(hist.read_text()),f.history);bad=state/'bad.csv';bad.write_text(TELE.read_text().replace('1300','1001'))
   r=subprocess.run([str(BIN),'replay',str(WF),sha(WF),str(state/'response.json'),str(hist),str(BASE),str(self.out),str(bad)],capture_output=True,text=True,timeout=25);self.bad(r,'nonmonotonic telemetry')
if __name__=='__main__':unittest.main(verbosity=2)
