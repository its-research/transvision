"""Only byte transport on Mac. Each explicitly approved release stage runs on112."""
from pathlib import Path
import argparse,base64,json,subprocess,shlex
from clearml.backend_api.session import Session
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-SparseCoop-fetch-heap-pipeline-preparation-20261102');mode=p['mode'];prep=json.loads((root/'held-gc-package-preparation.json').read_bytes())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert prep['asset']['sha256']=='d97ca98d8bd645d1624e2144c044bff58dbbee4a24df98e322236a041f7fe9a7' and prep['asset']['bytes']==133120
assert sha(root/'gc-worker-pipeline-candidate.tar')==prep['asset']['sha256']
for n,key in [('gc-only-clearml-bootstrap.py','bootstrap'),('publish_gc_control_once.py','publisher'),('dispatch_gc_control_once.py','dispatcher'),('collect_gc_outputs.py','registered_collector'),('validate_heap_worker_evidence.py','reader'),('heap_evidence_contract.py','evidence_contract')]:assert sha(root/n)==prep[key]['sha256']
if mode in ('publish','dispatch'):
 raw=base64.b64decode(p['authorization'],validate=True);g=json.loads(raw)
 assert g['human_approved'] is True and g['package_sha256']==prep['asset']['sha256'] and g['package_bytes']==133120
 sys.path.insert(0,str(root))
 from publish_gc_control_once import validate_heap_authority
 validate_heap_authority(g)
 f=root/'specific-gc-control-authorization.json'
 if f.exists():assert f.read_bytes()==raw
 else:f.write_bytes(raw)
control=root/'release-control';control.mkdir(exist_ok=True)
(root/'collector-namespace').mkdir(exist_ok=True)
for n in ('cache','tmp'):(control/n).mkdir(exist_ok=True)
bootstrap=r"""
from pathlib import Path
import sys,os,json,runpy,datetime,shutil,importlib.util
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
folder=Path('/candidate');sys.path.insert(0,str(folder));mode=p['mode']
if mode=='publish':entry='publish_gc_control_once.py';flag='--explicit-package-publication-approved'
elif mode=='dispatch':
 spec=importlib.util.spec_from_file_location('GC_native_original_dispatch_fresh_guard',folder/'dispatch_gc_control_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 from clearml.backend_api.session import Session
 def api(service,action,body):
  r=Session().send_request(service,action,json=body);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']
 try:
  m.worker_gate(api('workers','get_all',{})['workers'],datetime.datetime.now(datetime.timezone.utc))
  for q in (m.Q4,m.Q8):assert not api('queues','get_by_id',{'queue':q})['queue'].get('entries')
 except AssertionError:
  print(json.dumps(dict(held=True,reason='Preserve physical worker or queue admission',experiment_attempt_started=False)));raise SystemExit(0)
 entry='dispatch_gc_control_once.py';flag='--explicit-CPU-GC-worker-once-approved'
else:
 from clearml import Task
 attempt=json.loads((folder/'gc-execution-once.json').read_bytes());t=Task.get_task(task_id=attempt['task_id']);t.reload()
 if str(t.status) not in ('completed','failed','stopped'):
  print(json.dumps(dict(held=True,status=str(t.status),collector_attempt_consumed=False)));raise SystemExit(0)
 need=2*sum(a.size for a in t.artifacts.values())+8*1024**3
 if shutil.disk_usage('/control').free<=need:
  print(json.dumps(dict(held=True,reason='Original complete artifact storage floor',collector_attempt_consumed=False)));raise SystemExit(0)
 with (folder/'terminal-collection-once.json').open('x') as f:json.dump(dict(task_id=t.id,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),automatic_retry=False),f)
 sys.argv=[str(folder/'collect_gc_outputs.py'),'--task-id',t.id,'--output',p['output']];runpy.run_path(sys.argv[0],run_name='__main__');raise SystemExit(0)
sys.argv=[str(folder/entry),flag];runpy.run_path(sys.argv[0],run_name='__main__')
"""
# Metadata helper container is ephemeral; held checks create no scientific attempt.
cmd=['docker','run','-i','--read-only','--gpus','all','--mount','type=bind,src='+str(root)+',dst=/candidate','--mount','type=bind,src='+str(root/'collector-namespace')+',dst=/Volumes/Data/test/recover-before-fuse','--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',bootstrap]
output='/Volumes/Data/test/recover-before-fuse/SparseCoop-fetch-heap-control-terminal-readback-20261102'
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],mode=mode,output=output)).encode(),capture_output=True)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),stage=mode,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),credentials_saved=False,automatic_retry=False)
held=False
if r.returncode==0 and r.stdout.strip():
 try:held=json.loads(r.stdout.splitlines()[-1]).get('held',False)
 except (ValueError,AttributeError):pass
if not held:
 f=root/(mode+'-controller-result.json')
 with f.open('x') as stream:json.dump(result,stream,indent=2)
result['held']=held
if mode in ('publish','dispatch'):
 f=root/('gc-publication-once.json' if mode=='publish' else 'gc-execution-once.json')
 if f.exists():result.update(record=json.loads(f.read_bytes()),record_SHA256=sha(f))
if mode=='collect' and not held:
 folder=root/'collector-namespace'/Path(output).relative_to('/Volumes/Data/test/recover-before-fuse');files=[]
 if folder.exists():
  for q in sorted(folder.rglob('*')):
   if not q.is_file():continue
   assert not q.is_symlink();raw=q.read_bytes();files.append(dict(name=str(q.relative_to(folder)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()))
 result['files']=files;result['qualification_complete']=(folder/'complete-heap-fetch-control-readback.json').is_file()
print(json.dumps(result))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['publish','dispatch','collect']);ap.add_argument('--authorization',type=Path);a=ap.parse_args();p={'mode':a.mode,'token':Session().add_auth_headers({})['Authorization'].split(' ',1)[1]}
 if a.mode in ('publish','dispatch'):
  assert a.authorization is not None;p['authorization']=base64.b64encode(a.authorization.read_bytes()).decode()
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
 assert r.returncode==0,r.stderr
 v=json.loads(r.stdout)
 if v.get('held'):print(json.dumps({k:x for k,x in v.items() if k!='files'}));return
 if a.mode=='collect' and v.get('files'):
  out=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-fetch-heap-control-terminal-readback-20261102');out.mkdir()
  for row in v['files']:
   rel=Path(row['name']);assert not rel.is_absolute() and '..' not in rel.parts;q=out/rel;q.parent.mkdir(parents=True,exist_ok=True)
   with q.open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
   row['data']=base64.b64encode(q.read_bytes()).decode()
  verify="import sys,json,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_complete_SHA_on112=True,files=[{k:r[k] for k in ('name','bytes','sha256')} for r in p['files']])))"
  result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps({'files':v['files']}),capture_output=True,text=True);assert result.returncode==0,result.stderr
  with (out/'saved-files-full-SHA-on112.json').open('x') as f:f.write(result.stdout+'\n')
 with (H/(a.mode+'-controller-result.json')).open('x') as f:json.dump({k:x for k,x in v.items() if k!='files'},f,indent=2)
 print(json.dumps({k:x for k,x in v.items() if k!='files'}))
 if v['exit']!=0:raise SystemExit(v['exit'])
if __name__=='__main__':main()
