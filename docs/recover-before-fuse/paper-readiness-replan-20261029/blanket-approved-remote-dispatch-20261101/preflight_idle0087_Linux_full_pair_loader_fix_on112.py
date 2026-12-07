from pathlib import Path
import subprocess,json,shlex
D=Path(__file__).absolute().parent
code=r'''
from pathlib import Path
import json,sys,subprocess,hashlib,datetime
r=Path('/home/lbin/rbf-approved-idle0087-Linux-pair-candidate-20261102');p=json.loads((r/'loader-fixed-preparation.json').read_bytes());assert not (r/'source-preflight-loader-fix-start.json').exists()
ns=Path(p['namespace']);folder=ns/Path(p['logical_folder']).relative_to('/Volumes/Data/test/recover-before-fuse')
for file,pin in [('compare_once.py',p['entry_SHA256']),('independent_readback.py',p['reader_SHA256'])]:assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==pin
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
cmd=['docker','run','--name','rbf-idle0087-Linux-full-pair-source-preflight-20261102-loader-fix','--read-only','--network=none','--gpus','all','--mount','type=bind,src='+str(ns)+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(folder)+',dst=/prepare,readonly','--entrypoint=/usr/bin/python3.12','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','/prepare/preflight.py']
(r/'source-preflight-loader-fix-start.json').write_text(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'command':cmd,'numeric_pair_started':False},indent=2)+'\n')
x=subprocess.run(cmd,text=True,capture_output=True);out={'at':datetime.datetime.now().astimezone().isoformat(),'exit':x.returncode,'stdout':x.stdout,'stderr':x.stderr,'actual_numeric_pair_or_model_execution':False};(r/'source-preflight-loader-fix-result.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],text=True,capture_output=True,timeout=60)
with (D/'idle0087-Linux-full-pair-source-preflight-loader-fix-execution-20261102.json').open('x') as f:json.dump({'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
x=json.loads(r.stdout)
with (D/'idle0087-Linux-full-pair-source-preflight-loader-fix-20261102.json').open('x') as f:json.dump(x,f,indent=2)
if x['exit']:raise SystemExit(x['stderr'])
print(x['stdout'])
