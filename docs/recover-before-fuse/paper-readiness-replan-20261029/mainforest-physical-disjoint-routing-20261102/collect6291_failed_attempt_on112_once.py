"""Run the pinned terminal collector on112; Mac transports and saves bytes only."""
from pathlib import Path
from clearml.backend_api.session import Session
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
C=B/'forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026'
I=C.parent
REMOTE=r'''
import sys,json,base64,hashlib,subprocess,datetime
from pathlib import Path
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-6291e528-terminal-readback-20261102');root.mkdir(exist_ok=False)
namespace=root/'namespace';namespace.mkdir();control=root/'control';control.mkdir();(control/'cache').mkdir();(control/'tmp').mkdir()
base=Path('/Volumes/Data/test/recover-before-fuse')
for row in p['files']:
 rel=Path(row['path']).relative_to(base);q=namespace/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(base64.b64decode(row['data'],validate=True))
pins={'collect_original_namespace_repair_outputs_20261102.py':'4ec881f875f3a312cf5edc98338637278f0fd6356f18e2708f1efd18654cfaf9','verify_split_disjoint_four_full46_scope_20261102.py':'fd2cf94178aa2f109d80e666861f38c805b889d59a8cfb21f2510591880826aa','verify_registered_attempt_archive.py':'e95fb32715801ecc0acea749b40abc461cc7e53d23491ff009d8033a8539e7fd','verify_collected_full46_scope.py':'e62d6aa0e6ebba16cd2473678518e3c4ab0382535b886af83f5d2e0feeb85aaf'}
for row in p['files']:
 q=namespace/Path(row['path']).relative_to(base)
 if q.name in pins:assert hashlib.sha256(q.read_bytes()).hexdigest()==pins[q.name]
entry=Path(p['entry']);c=entry.parent
sub=json.loads((namespace/c.relative_to(base)/'authorized-full46-original-namespace-retry-20261102.json').read_bytes());assert sub['task_id']=='6291e52825e245a08c9a113fd80d1707' and sub['automatic_retry'] is False
code="""
import sys,json,os,runpy
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
from clearml import Task
t=Task.get_task(task_id='6291e52825e245a08c9a113fd80d1707');t.reload();assert str(t.status)=='failed'
sys.argv=[p['entry']];runpy.run_path(p['entry'],run_name='__main__')
"""
cmd=['docker','run','-i','--read-only','--gpus','all','--mount','type=bind,src='+str(namespace)+',dst='+str(base),'--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],entry=str(entry))).encode(),capture_output=True)
status=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),original_pinned_collector_used=True,automatic_retry=False,Mac_computation=False)
(root/'execution.json').write_text(json.dumps(status,indent=2)+'\n')
out=namespace/c.relative_to(base)/'terminal-readback-6291e52825e245a08c9a113fd80d1707';files=[]
if out.exists():
 for q in sorted(out.rglob('*')):
  if not q.is_file():continue
  assert not q.is_symlink();b=q.read_bytes();files.append(dict(name=str(q.relative_to(out)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
status['files']=files;print(json.dumps(status))
'''
from clearml import Task
target=Task.get_task(task_id='6291e52825e245a08c9a113fd80d1707');target.reload()
if str(target.status)!='failed':
 print(json.dumps(dict(held=True,status=str(target.status),terminal_failure_collection_not_started=True)));raise SystemExit(0)
assert target.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3'
entry=C/'collect_original_namespace_repair_outputs_20261102.py'
paths=[entry,C/'verify_split_disjoint_four_full46_scope_20261102.py',C/'authorized-full46-original-namespace-retry-20261102.json',I/'verify_registered_attempt_archive.py',I/'verify_collected_full46_scope.py']
payload=dict(token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1],entry=str(entry),files=[dict(path=str(f),data=base64.b64encode(f.read_bytes()).decode()) for f in paths])
out=B/'mainforest2027-6291e528-failed-terminal-readback-20261102';out.mkdir(exist_ok=False)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
with (out/'transport-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,automatic_retry=False),f,indent=2)
assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
for row in v['files']:
 rel=Path(row['name']);assert not rel.is_absolute() and '..' not in rel.parts;q=out/rel;q.parent.mkdir(parents=True,exist_ok=True)
 with q.open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
 row['data']=base64.b64encode(q.read_bytes()).decode()
verify="import sys,json,base64,hashlib;p=json.load(sys.stdin)\nfor r in p['files']:\n b=base64.b64decode(r['data']);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_full_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(dict(files=v['files'])),capture_output=True,text=True);assert r.returncode==0,r.stderr
(out/'saved-files-full-SHA-on112.json').write_text(r.stdout+'\n');(out/'original-collector-execution.json').write_text(json.dumps({k:x for k,x in v.items() if k!='files'},indent=2)+'\n')
print(json.dumps(dict(output=str(out),exit=v['exit'],files=len(v['files']),saved_SHA_readback_passed=True)))
if v['exit']!=0:raise SystemExit(v['exit'])
