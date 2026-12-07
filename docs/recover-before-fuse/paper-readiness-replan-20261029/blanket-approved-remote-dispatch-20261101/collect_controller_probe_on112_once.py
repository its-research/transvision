"""Execute the original registered-diagnostic collector on112; Mac stores bytes."""
from pathlib import Path
from clearml.backend_api.session import Session
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-controller-mount-dispatch-20261101');B=Path('/Volumes/Data/test/recover-before-fuse');rel=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/cgroup-controller-routing-candidate-20261030');src=root/'namespace'/rel;code=base64.b64decode(p['collector'],validate=True);assert hashlib.sha256(code).hexdigest()=='3e137912db9fa8855e846301d555cb1ec2aa08e3dfd83f45bb92c71b281e95b9';assert not (src/'approved-collector-readback').exists();(src/'collect_probe_once.py').write_bytes(code)
bootstrap=r"""
import sys,os,json,runpy
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache';sys.argv=[p['collector'],'--output',p['output']];runpy.run_path(p['collector'],run_name='__main__')
"""
collector=str(B/rel/'collect_probe_once.py');output=str(B/rel/'approved-collector-readback');image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';cmd=['docker','run','-i','--name','rbf-approved-controller-mount-collector-20261101','--read-only','--mount','type=bind,src='+str(root/'namespace')+',dst='+str(B),'--mount','type=bind,src='+str(root/'control')+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python',image,'-B','-c',bootstrap]
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],collector=collector,output=output)).encode(),capture_output=True);(root/'collector.stdout.log').write_bytes(r.stdout);(root/'collector.stderr.log').write_bytes(r.stderr)
if r.returncode:print(json.dumps(dict(exit=r.returncode,stderr=r.stderr.decode())));raise SystemExit(r.returncode)
files=[]
for q in sorted((src/'approved-collector-readback').iterdir()):
 raw=q.read_bytes();files.append(dict(name=q.name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()))
print(json.dumps(dict(exit=0,files=files,collector_stdout=r.stdout.decode(),credentials_saved=False)))
'''
assert not (D/'controller-probe-readback').exists();payload=dict(collector=base64.b64encode((P/'cgroup-controller-routing-candidate-20261030/collect_probe_once.py').read_bytes()).decode(),token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1]);r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=150)
with (D/'controller-probe-collector-remote-result.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,credentials_saved=False),f,indent=2)
assert r.returncode==0,r.stderr;data=json.loads(r.stdout);out=D/'controller-probe-readback';out.mkdir()
for row in data['files']:
 with (out/row['name']).open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
 row['data']=base64.b64encode((out/row['name']).read_bytes()).decode()
verify="import sys,json,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n raw=base64.b64decode(r['data'],validate=True);assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ('name','bytes','sha256')} for r in p['files']],numeric_or_model_execution=False)))"
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(dict(files=data['files'])),capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr
with (out/'complete-SHA-readback.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
