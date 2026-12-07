"""Mac transports bytes; unchanged fixed dispatcher and all SHA execute on112.
A busy-worker observation holds before any attempt marker or task creation.
"""
from pathlib import Path
import base64,json,shlex,subprocess,datetime
from clearml.backend_api.session import Session
D=Path(__file__).absolute().parent
S=D.parent.parent/'SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030/report-source-path-fix-20261101'
session=Session()
r=session.send_request('workers','get_all',json={});r.raise_for_status();data=r.json();assert data['meta']['result_code']==200
own=[w for w in data['data']['workers'] if w['id'].startswith('ubuntu26-2:')]
expected={'ubuntu26-2:gpu0,1,2,3,4,5,6,7','ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
assert {w['id'] for w in own}==expected
if any(w.get('task') for w in own):
 print(json.dumps(dict(held=True,reason='Preserve active tasks on overlapping ubuntu26 physical GPUs',workers=[{'id':w['id'],'task':w.get('task')} for w in own],new_attempt_started=False,at=datetime.datetime.now().astimezone().isoformat())));raise SystemExit(0)
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-GC24-report-path-repair-20261102');assert not root.exists();root.mkdir()
ns=root/'namespace';control=root/'control';control.mkdir();(control/'cache').mkdir();(control/'tmp').mkdir()
B=Path('/Volumes/Data/test/recover-before-fuse');rel=Path('local-workspace/transvision/docs/recover-before-fuse/SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030/report-source-path-fix-20261101');src=ns/rel;src.mkdir(parents=True)
pins={'dispatch_gc_control_once.py':'b1d9709b7780eeafb1829cb6ca23ebfc5934f8754af75231dd19062a9ff8de56','gc-only-clearml-bootstrap.py':'eaa8a9436a753b9ed94a4b6d62a30fdfe3b5adc6ac3b500776da2992c29504df','specific-gc-control-authorization.json':'b6ccb096686e112a9b6345c2de0e1d6c738d4b284ecdf115f1420b250a5d1932'}
for name,b64 in p['files'].items():
 raw=base64.b64decode(b64,validate=True);assert hashlib.sha256(raw).hexdigest()==pins[name];(src/name).write_bytes(raw)
prior=Path('/home/lbin/rbf-approved-SparseCoop-GC24-release-20261101/namespace/local-workspace/transvision/docs/recover-before-fuse/SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030/gc-publication-once.json')
raw=prior.read_bytes();pub=json.loads(raw);assert pub['stage']=='completed' and pub['full_SHA_readback_passed'] is True
assert pub['sha256']=='69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303' and pub['bytes']==112640
(src/'gc-publication-once.json').write_bytes(raw)
bootstrap=r"""
import os,sys,json,runpy
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache';sys.argv=[p['entry'],'--explicit-CPU-GC-worker-once-approved'];runpy.run_path(p['entry'],run_name='__main__')
"""
cmd=['docker','run','-i','--name','rbf-approved-GC24-report-path-repair-dispatch-20261102','--read-only','--mount','type=bind,src='+str(ns)+',dst='+str(B),'--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',bootstrap]
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],entry=str(B/rel/'dispatch_gc_control_once.py'))).encode(),capture_output=True)
(root/'stdout.log').write_bytes(r.stdout);(root/'stderr.log').write_bytes(r.stderr)
f=src/'gc-execution-once.json';result=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),credentials_saved=False,automatic_retry=False,package_republished=False)
if f.exists():result.update(submission=json.loads(f.read_bytes()),submission_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
(root/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));raise SystemExit(r.returncode)
'''
files={n:base64.b64encode((S/n).read_bytes()).decode() for n in ['dispatch_gc_control_once.py','gc-only-clearml-bootstrap.py']}
files['specific-gc-control-authorization.json']=base64.b64encode((D/'GC24-report-path-repair-authorization.json').read_bytes()).decode()
payload=dict(files=files,token=session.add_auth_headers({})['Authorization'].split(' ',1)[1])
with (D/'GC24-report-path-repair-local-once.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),automatic_retry=False),f)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
with (D/'GC24-report-path-repair-remote-result.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
print(r.stdout)
