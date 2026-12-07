"""Stage frozen collector; --execute collects terminal artifacts once on112."""
from pathlib import Path
import argparse,json,base64,shlex,subprocess
D=Path(__file__).absolute().parent;P=D.parent
S=P.parent/'SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030'
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,tarfile,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-GC24-report-path-repair-20261102')
B=Path('/Volumes/Data/test/recover-before-fuse');rel=Path('local-workspace/transvision/docs/recover-before-fuse/SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030/report-source-path-fix-20261101');src=root/'namespace'/rel
pins={'collect_gc_outputs.py':'df42ab621cd07094f8769184d5355f03ead8f95af7c47cf7384604fe6d0dcfad','validate_gc_worker_evidence.py':'db60fc0cdecf3afdd4ce674405ba902dad70248dcf71b7f88b341d3c7931f519'}
for n,b in p['files'].items():
 raw=base64.b64decode(b,validate=True)
 if n in pins:assert hashlib.sha256(raw).hexdigest()==pins[n]
 if (src/n).exists():assert (src/n).read_bytes()==raw
 else:(src/n).write_bytes(raw)
oldsrc=Path('/home/lbin/rbf-approved-SparseCoop-GC24-release-20261101/namespace/local-workspace/transvision/docs/recover-before-fuse/SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030')
oldraw=(oldsrc/'held-gc-package-preparation.json').read_bytes();assert hashlib.sha256(oldraw).hexdigest()=='ad67e6f1be9e9b230229f03f09e799b3cc353c8a10bd058e0f21ce2e5b655f7f'
old=json.loads(oldraw);new=json.loads((src/'held-gc-package-preparation.json').read_bytes())
assert new['bootstrap']['sha256']=='eaa8a9436a753b9ed94a4b6d62a30fdfe3b5adc6ac3b500776da2992c29504df' and new['dispatcher']['sha256']=='b1d9709b7780eeafb1829cb6ca23ebfc5934f8754af75231dd19062a9ff8de56'
assert old['bootstrap']['sha256']=='d31ba818ad8ebac4512390798d63e9dfc7cac5242c3ec608a7ffa32523644687' and 'dispatcher' not in old
for key in ('bootstrap','dispatcher'):old.pop(key,None);new.pop(key)
assert old==new,'No scientific/source scope change in repaired metadata'
raw=(oldsrc/'gc-worker-pipeline-candidate.tar').read_bytes();assert len(raw)==112640 and hashlib.sha256(raw).hexdigest()=='69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303'
if (src/'gc-worker-pipeline-candidate.tar').exists():assert (src/'gc-worker-pipeline-candidate.tar').read_bytes()==raw
else:(src/'gc-worker-pipeline-candidate.tar').write_bytes(raw)
with tarfile.open(src/'gc-worker-pipeline-candidate.tar') as t:
 assert t.extractfile('gc-control-source-pins.json').read()==(src/'gc-control-source-pins.json').read_bytes()
 assert t.extractfile('validate_gc_worker_evidence.py').read()==(src/'validate_gc_worker_evidence.py').read_bytes()
if not p['execute']:
 print(json.dumps(dict(original_collector_and_validator_and_package_source_pins_bound=True,collector_attempt_consumed=False,remote_root=str(root),Mac_computation=False)));raise SystemExit(0)
bootstrap=r"""
from pathlib import Path
import sys,os,json,runpy,shutil,datetime
p=json.load(sys.stdin)
os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
from clearml import Task
t=Task.get_task(task_id='49b7ee412456475d9514b7f78ccbada6');t.reload()
if str(t.status) not in ['completed','failed','stopped']:
 print(json.dumps(dict(held_task_still_live=True,task_id=t.id,status=str(t.status),collector_attempt_consumed=False)));raise SystemExit(0)
need=sum(a.size for a in t.artifacts.values())+8*1024**3
if shutil.disk_usage('/control').free<=need:
 print(json.dumps(dict(held_resource_floor=True,collector_attempt_consumed=False)));raise SystemExit(0)
marker=Path('/control/GC24-terminal-collector-once.json')
with marker.open('x') as f:json.dump(dict(task_id=t.id,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),automatic_retry=False),f)
folder=Path(p['source']);sys.path.insert(0,str(folder));sys.argv=[str(folder/'collect_gc_outputs.py'),'--task-id',t.id,'--output',p['output']];runpy.run_path(sys.argv[0],run_name='__main__')
"""
output=B/'SparseCoop-GC24-report-path-repair-terminal-readback-20261102'
assert not (root/'collector-requested.json').exists()
(root/'collector-requested.json').write_text(json.dumps(dict(automatic_retry=False,task_id='49b7ee412456475d9514b7f78ccbada6')))
cmd=['docker','run','-i','--name','rbf-approved-GC24-repair-terminal-collector-20261102','--read-only','--mount','type=bind,src='+str(root/'namespace')+',dst='+str(B),'--mount','type=bind,src='+str(root/'control')+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',bootstrap]
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],source=str(B/rel),output=str(output))).encode(),capture_output=True)
(root/'collector.stdout.log').write_bytes(r.stdout);(root/'collector.stderr.log').write_bytes(r.stderr)
files=[];out=root/'namespace'/output.relative_to(B)
if out.exists():
 for q in sorted(out.rglob('*')):
  if not q.is_file():continue
  assert not q.is_symlink();raw=q.read_bytes();files.append(dict(name=str(q.relative_to(out)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()))
print(json.dumps(dict(exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),files=files,remote_output=str(out),automatic_retry=False)))
'''
ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');a=ap.parse_args()
payload=dict(execute=a.execute,files={n:base64.b64encode(((S/'report-source-path-fix-20261101'/n) if n=='held-gc-package-preparation.json' else (S/n)).read_bytes()).decode() for n in ['collect_gc_outputs.py','validate_gc_worker_evidence.py','held-gc-package-preparation.json','gc-control-source-pins.json']})
if a.execute:
 from clearml import Task
 from clearml.backend_api.session import Session
 task=Task.get_task(task_id='49b7ee412456475d9514b7f78ccbada6');task.reload()
 if str(task.status) not in ['completed','failed','stopped']:
  print(json.dumps(dict(held_task_still_live=True,status=str(task.status),collector_attempt_consumed=False)))
  raise SystemExit(0)
 payload['token']=Session().add_auth_headers({})['Authorization'].split(' ',1)[1]
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=240);assert r.returncode==0,r.stderr
d=json.loads(r.stdout)
if a.execute:
 out=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-GC24-report-path-repair-terminal-readback-20261102')
 if d['files']:
  out.mkdir()
  for row in d['files']:
   rel=Path(row['name']);assert not rel.is_absolute() and '..' not in rel.parts
   q=out/rel;q.parent.mkdir(parents=True,exist_ok=True)
   with q.open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
   row['data']=base64.b64encode(q.read_bytes()).decode()
  verify="import sys,json,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
  v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(dict(files=d['files'])),capture_output=True,text=True,timeout=60);assert v.returncode==0,v.stderr
  with (out/'all-saved-files-SHA-readback.json').open('x') as f:f.write(v.stdout+'\n')
 with (D/'GC24-repair-terminal-collector-result.json').open('x') as f:json.dump({k:v for k,v in d.items() if k!='files'},f,indent=2)
else:
 with (D/'GC24-repair-terminal-collector-staged.json').open('x') as f:json.dump(d,f,indent=2)
print(json.dumps({k:v for k,v in d.items() if k!='files'}))
