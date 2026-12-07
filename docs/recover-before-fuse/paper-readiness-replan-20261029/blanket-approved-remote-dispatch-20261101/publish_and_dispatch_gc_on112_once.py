"""Byte transport only on Mac; original release and dispatch execute on112."""
from pathlib import Path
import base64,json,shlex,subprocess
from clearml.backend_api.session import Session
D=Path(__file__).absolute().parent
P=D.parent
S=P.parent/'SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030'
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin)
root=Path('/home/lbin/rbf-approved-SparseCoop-GC24-release-20261101')
assert not root.exists(), 'Never repeat this release attempt'
root.mkdir();ns=root/'namespace';ns.mkdir();control=root/'control';control.mkdir()
for n in ['cache','tmp']:(control/n).mkdir()
B=Path('/Volumes/Data/test/recover-before-fuse')
rel=Path('local-workspace/transvision/docs/recover-before-fuse/SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030')
src=ns/rel;src.mkdir(parents=True)
pins={'publish_gc_control_once.py':'bb79fe1452e9b3a0dc319b1233c4a779145745ca567f93ea528ae8189e8e27c4','dispatch_gc_control_once.py':'ef3009b3c24be5e8f9fcdb96ca06fc1fdbea68e5fd23beabe51a111c6d14b763','gc-only-clearml-bootstrap.py':'d31ba818ad8ebac4512390798d63e9dfc7cac5242c3ec608a7ffa32523644687','gc-worker-pipeline-candidate.tar':'69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303'}
assert set(p['files'])==set(pins)
for name,b in p['files'].items():
 raw=base64.b64decode(b,validate=True);assert hashlib.sha256(raw).hexdigest()==pins[name]
 (src/name).write_bytes(raw)
grant=dict(human_approved=True,human_reply='未授权的授权',umbrella_authorization=p['umbrella'],package_sha256=pins['gc-worker-pipeline-candidate.tar'],package_bytes=112640,destination='http://10.100.34.118:8081',publication_once=True,CPU_GC_worker_control_once=True,new_model_retry_authorized=False,automatic_retry=False)
(src/'specific-gc-control-authorization.json').write_text(json.dumps(grant,indent=2)+'\n')
bootstrap=r"""
import sys,os,json,runpy
p=json.load(sys.stdin)
os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
sys.argv=[p['entry'],p['flag']];runpy.run_path(p['entry'],run_name='__main__')
"""
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
stages=[('publication','publish_gc_control_once.py','--explicit-package-publication-approved'),('dispatch','dispatch_gc_control_once.py','--explicit-CPU-GC-worker-once-approved')]
results=[]
for stage,entry,flag in stages:
 cmd=['docker','run','-i','--name','rbf-approved-GC24-'+stage+'-20261101','--read-only','--mount','type=bind,src='+str(ns)+',dst='+str(B),'--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python',image,'-B','-c',bootstrap]
 started=datetime.datetime.now(datetime.timezone.utc).isoformat()
 r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],entry=str(B/rel/entry),flag=flag)).encode(),capture_output=True)
 (root/(stage+'.stdout.log')).write_bytes(r.stdout);(root/(stage+'.stderr.log')).write_bytes(r.stderr)
 results.append(dict(stage=stage,exit=r.returncode,started_UTC=started,finished_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),stderr=r.stderr.decode()))
 if r.returncode:break
files=[]
for name in ['specific-gc-control-authorization.json','gc-publication-once.json','gc-execution-once.json']:
 q=src/name
 if q.exists():
  b=q.read_bytes();files.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
out=dict(stages=results,files=files,remote_root=str(root),credentials_saved=False,automatic_retry=False)
(root/'result-metadata.json').write_text(json.dumps({k:v for k,v in out.items() if k!='files'},indent=2)+'\n')
print(json.dumps(out))
'''
assert not (D/'GC24-release-local-once.json').exists()
with (D/'GC24-release-local-once.json').open('x') as f:
 json.dump(dict(umbrella=str(P/'current-pending-requests-blanket-human-approval-20261101.json'),automatic_retry=False),f)
payload=dict(umbrella=str(P/'current-pending-requests-blanket-human-approval-20261101.json'),files={n:base64.b64encode((S/n).read_bytes()).decode() for n in ['publish_gc_control_once.py','dispatch_gc_control_once.py','gc-only-clearml-bootstrap.py','gc-worker-pipeline-candidate.tar']},token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1])
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=240)
assert r.returncode==0,r.stderr
out=json.loads(r.stdout);saved=D/'GC24-release-readback';saved.mkdir()
for item in out['files']:
 with (saved/item['name']).open('xb') as f:f.write(base64.b64decode(item['data'],validate=True))
 item['data']=base64.b64encode((saved/item['name']).read_bytes()).decode()
verify="import json,sys,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(dict(files=out['files'])),capture_output=True,text=True,timeout=30)
assert v.returncode==0,v.stderr
with (saved/'complete-SHA-readback.json').open('x') as f:f.write(v.stdout+'\n')
with (D/'GC24-release-remote-result.json').open('x') as f:json.dump({k:v for k,v in out.items() if k!='files'},f,indent=2)
print(json.dumps({k:v for k,v in out.items() if k!='files'}))
