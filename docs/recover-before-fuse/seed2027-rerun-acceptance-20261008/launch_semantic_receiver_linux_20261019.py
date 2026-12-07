import json,hashlib,base64,subprocess,shlex
from pathlib import Path
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');bundle=p/'semantic-receiver-linux-package-20261019';out=p/'semantic-receiver-linux-launch-20261019.json';assert not out.exists();assert not (p.parent/'teacher-compact-storage-20261014/eta-storage-exact-retry-authorization-20261019.json').exists()
pins=json.loads((bundle/'source-pins.json').read_bytes())
for n,h in pins.items():assert hashlib.sha256((bundle/n).read_bytes()).hexdigest()==h
code=r'''
import json,hashlib,base64,subprocess,os
from pathlib import Path
p=json.load(__import__('sys').stdin);r=Path('/home/lbin/rbf-semantic-receiver-controls-20261019');assert not r.exists()
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
assert not Path('/home/lbin/rbf-shared-forest-teacher-storage-slot/active.json').exists()
r.mkdir();(r/'output').mkdir()
for n,v in p['files'].items():
 rel=Path(n);assert not rel.is_absolute() and '..' not in rel.parts
 b=base64.b64decode(v['data'],validate=True);assert hashlib.sha256(b).hexdigest()==v['sha256'];f=r/rel;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
with (r/'harness.log').open('xb') as log:
 child=subprocess.Popen(['python3','-u',str(r/'harness.py')],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 child.stdin.write(b'{}');child.stdin.close()
print(json.dumps(dict(root=str(r),supervisor_PID=child.pid,scientific_acceptance=False)))
'''
value={'files':{str(f.relative_to(bundle)):{'data':base64.b64encode(f.read_bytes()).decode(),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in bundle.rglob('*') if f.is_file()}}
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(value),capture_output=True,text=True,timeout=30);v=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,source_pins=pins,scientific_acceptance=False)
with out.open('x') as f:json.dump(v,f,indent=2)
print(json.dumps({'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}));raise SystemExit(r.returncode)
