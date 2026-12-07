"""Opaque proof readback; all exact saved-byte SHA comparison on112."""
from pathlib import Path
import json,subprocess,shlex,base64
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import json,base64,hashlib
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');R=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101/disk-collection-route-candidate-20261102'
paths={'disk-source-controls-exact.json':R/'software-controls-on112.json','disk-supervisor-controls-exact.json':R/'supervisor-source-controls-on112.json','disk-runtime-preflight-terminal.json':root/'unit6-disk-candidate-source-preflight-once-20261102/terminal.json','disk-source-audit-manifest.json':root/'unit6-disk-candidate-readonly-source-audit-20261102/stdout.log','disk-source-audit-terminal.json':root/'unit6-disk-candidate-readonly-source-audit-20261102/terminal.json'}
rows=[]
for name,path in paths.items():
 b=path.read_bytes();assert 0<len(b)<2*1024**2
 rows.append(dict(name=name,path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
print(json.dumps(rows))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=60);assert r.returncode==0,r.stderr
rows=json.loads(r.stdout)
for row in rows:
 assert Path(row['name']).name==row['name']
 with (D/row['name']).open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
 row['data']=base64.b64encode((D/row['name']).read_bytes()).decode()
for name in ['disk_collection_capacity_gate.py','disk_failed_preservation_capacity_gate.py','complete_unit6_pipeline_linux_disk_once.py','disk-route-source-pins.json']:
 rows.append(dict(name=name,source_filename=name,data=base64.b64encode((D/name).read_bytes()).decode()))
verify=r'''
from pathlib import Path
import sys,json,base64,hashlib
p=json.load(sys.stdin);R=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101/disk-collection-route-candidate-20261102');rows=[]
for r in p:
 b=base64.b64decode(r['data'],validate=True)
 path=R/r['source_filename'] if 'source_filename' in r else Path(r['path'])
 assert b==path.read_bytes()
 rows.append(dict(name=r['name'],bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),saved_bytes_equal_remote_original=True))
print(json.dumps(dict(all_saved_files_full_SHA_verified_on112=True,Mac_computation=False,files=rows)))
'''
v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(rows),capture_output=True,text=True,timeout=60);assert v.returncode==0,v.stderr
with (D/'complete-saved-preparation-SHA-readback-on112.json').open('x') as f:f.write(v.stdout+'\n')
print(v.stdout)
