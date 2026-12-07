"""Run the unmodified authorized unit6 controller on112 after idle metadata gate."""
from pathlib import Path
import argparse,json,subprocess,shlex,base64,datetime
from clearml.backend_api.session import Session
D=Path(__file__).absolute().parent
ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['probe','production','collect-probe'],required=True);a=ap.parse_args()
if a.stage=='production':
 # The original independent pipeline pins darwin and a macOS BLAS library.
 # Source-only staging is not Linux numerical/runtime qualification.
 proof=D/'unit6-independent-Linux-runtime-route-qualified.json'
 if not proof.exists():
  print(json.dumps(dict(held_Linux_independent_runtime_route_unqualified=True,production_attempt_consumed=False,original_Mac_runtime_gate_not_bypassed=True)))
  raise SystemExit(0)
 route=json.loads(proof.read_bytes())
 assert route['original_numeric_source_and_tolerances_preserved'] is True
 assert route['Linux_runtime_and_full_input_source_preflight_passed_on_remote'] is True
 assert route['full_remote_resource_and_storage_route_qualified'] is True
session=Session()
if a.stage!='collect-probe':
 r=session.send_request('workers','get_all',json={});r.raise_for_status();rows=r.json()['data']['workers']
 own=[w for w in rows if w['id'].startswith('ubuntu26-2:')]
 expected={'ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7','ubuntu26-2:gpu0,1,2,3,4,5,6,7'}
 assert {w['id'] for w in own}==expected
 if any(w.get('task') for w in own):
  print(json.dumps(dict(held_physical_ubuntu26_overlap=True,source_or_probe_attempt_consumed=False,workers=[dict(id=w['id'],task=w.get('task')) for w in own])))
  raise SystemExit(0)
remote=r'''
from pathlib import Path
import sys,json,hashlib,subprocess,base64,datetime
p=json.load(sys.stdin);assert p['stage'] in ['probe','production','collect-probe']
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');B=Path('/Volumes/Data/test/recover-before-fuse');rel=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-held-original-complete-preparation-20261030');src=root/'namespace'/rel
assert hashlib.sha256((src/'dispatch_unit6_once.py').read_bytes()).hexdigest()=='287ad2f0fc08b56c0e118b132cf8d1b4c1710f1fe7691bf44613e78832e96e95'
assert hashlib.sha256((src/'specific-unit6-first-once-authorization.json').read_bytes()).hexdigest()=='b76ea797df9bc5693c992df8001c3b0d6470ef5a3fc253b7b0906554c967acd8'
control=root/'control';control.mkdir(exist_ok=True)
for n in ['cache','tmp']:(control/n).mkdir(exist_ok=True)
bootstrap=r"""
import os,json,sys,runpy
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
sys.path.insert(0,p['source'])
if p['stage']=='collect-probe':
 from collect_four_card_probe_once import main
 print(json.dumps(main()))
else:
 entry=p['source']+'/dispatch_unit6_once.py';sys.argv=[entry,'--stage',p['stage'],'--execute-authorized-once'];runpy.run_path(entry,run_name='__main__')
"""
stage=p['stage'];claim=control/(stage+'-SDK-control-request.json')
with claim.open('x') as f:json.dump(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,automatic_retry=False),f)
cmd=['docker','run','-i','--name','rbf-approved-unit6-'+stage+'-SDK-control-20261101','--read-only','--mount','type=bind,src='+str(root/'namespace')+',dst='+str(B),'--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',bootstrap]
r=subprocess.run(cmd,input=json.dumps(dict(stage=stage,token=p['token'],source=str(B/rel))).encode(),capture_output=True)
(control/(stage+'.stdout.log')).write_bytes(r.stdout);(control/(stage+'.stderr.log')).write_bytes(r.stderr)
names=['probe-execution-once.json','readonly-four-card-resource-probe-submission.json'] if stage=='probe' else ['production-execution-once.json','unit6-submission.json'] if stage=='production' else ['readonly-four-card-resource-full-readback.json','readonly-four-card-resource-collection-observed.json']
files=[]
for n in names:
 q=src/n
 if q.exists():
  b=q.read_bytes();files.append(dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
print(json.dumps(dict(stage=stage,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),files=files,credentials_saved=False,automatic_retry=False)))
'''
marker=D/('unit6-'+a.stage+'-SDK-local-once.json');assert not marker.exists()
with marker.open('x') as f:json.dump(dict(stage=a.stage,at=datetime.datetime.now().astimezone().isoformat(),automatic_retry=False),f)
payload=dict(stage=a.stage,token=session.add_auth_headers({})['Authorization'].split(' ',1)[1])
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=180);assert r.returncode==0,r.stderr
d=json.loads(r.stdout);out=D/('unit6-'+a.stage+'-SDK-readback');out.mkdir()
for row in d['files']:
 with (out/row['name']).open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
 row['data']=base64.b64encode((out/row['name']).read_bytes()).decode()
verify="import sys,json,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(dict(files=d['files'])),capture_output=True,text=True,timeout=30);assert v.returncode==0,v.stderr
with (out/'complete-SHA-readback.json').open('x') as f:f.write(v.stdout+'\n')
with (out/'SDK-execution-result.json').open('x') as f:json.dump({k:v for k,v in d.items() if k!='files'},f,indent=2)
print(json.dumps({k:v for k,v in d.items() if k!='files'}))
