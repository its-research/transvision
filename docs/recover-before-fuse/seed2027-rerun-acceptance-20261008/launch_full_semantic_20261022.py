"""Launch exactly one authorized full database semantic audit; never retry."""
import base64,hashlib,json,shlex,subprocess,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
BUNDLE=HERE/'full-semantic-package-20261022'
OUT=HERE/'full-semantic-bound-inputs-submission-20261022.json'
DEPLOY=r'''
import json,hashlib,base64,subprocess,os,sys,shutil
from pathlib import Path
p=json.load(sys.stdin);r=Path('/home/lbin/rbf-forest2027-full-semantics-20261022')
assert not r.exists()
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
assert not Path('/home/lbin/rbf-shared-forest-teacher-storage-slot/active.json').exists()
assert shutil.disk_usage(r.parent).free>34359738368
mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines());assert int(mem['MemAvailable'].split()[0])*1024>=8589934592
# Bind the original factor namespace again before creating an attempt.
base=Path('/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle')
for v in p['input_manifest']['files']:
 f=base/v['bundle_relative_path'];assert f.is_file() and not f.is_symlink();assert f.stat().st_size==v['bytes'];h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(1048576),b''):h.update(b)
 assert h.hexdigest()==v['sha256']
r.mkdir();(r/'output').mkdir()
for n,v in p['files'].items():
 rel=Path(n);assert not rel.is_absolute() and '..' not in rel.parts
 b=base64.b64decode(v['data'],validate=True);assert hashlib.sha256(b).hexdigest()==v['sha256'];f=r/rel;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
with (r/'harness.log').open('xb') as log:
 child=subprocess.Popen(['python3','-u',str(r/'harness.py')],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 child.stdin.write(json.dumps(p['request']).encode());child.stdin.close()
print(json.dumps(dict(root=str(r),supervisor_PID=child.pid,scientific_acceptance=False)))
'''

def main():
 assert not OUT.exists(),'preserve existing attempt; no automatic retry'
 pins=json.loads((BUNDLE/'source-pins.json').read_bytes())
 for n,h in pins.items():assert hashlib.sha256((BUNDLE/n).read_bytes()).hexdigest()==h
 from clearml import Task
 from clearml.backend_api.session import Session
 c=json.loads((BUNDLE/'sequential-rank-execution-contract-v3-20261019.json').read_bytes())
 t=Task.get_task(task_id=c['task_id']);old=Task.get_task(task_id='4e9019afec67453ba5a83e8401949991')
 assert str(t.status)=='completed' and t.get_parameters()==old.get_parameters()
 assert t.data.script.diff==old.data.script.diff and t.get_base_docker()==old.get_base_docker()
 assert t.get_parameters()['General/recipe_sha256']==c['recipe_sha256']
 artifacts={}
 for i in range(8):
  k='replay-rank'+str(i);a=t.artifacts[k];v=dict(sha256=a.hash,bytes=a.size,url=a.url)
  assert {k:v[k] for k in ('sha256','bytes')}==c['ranks'][i]['artifact'];artifacts[k]=v
 token=Session().token
 payload=dict(files={str(f.relative_to(BUNDLE)):dict(data=base64.b64encode(f.read_bytes()).decode(),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in BUNDLE.rglob('*') if f.is_file()},input_manifest=json.loads((HERE/'original-input-bundle-manifest-20261019.json').read_bytes()),request=dict(producer_id=t.id,producer_status=str(t.status),artifacts=artifacts,token=token))
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(DEPLOY)],input=json.dumps(payload),capture_output=True,text=True,timeout=60)
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),returncode=result.returncode,stdout=result.stdout.replace(token,'[REDACTED]'),stderr=result.stderr.replace(token,'[REDACTED]'),source_pins=pins,producer_id=t.id,artifacts=artifacts,scientific_acceptance=False,teacher_mutated=False)
 with OUT.open('x') as f:json.dump(record,f,indent=2)
 print(json.dumps({k:record[k] for k in ('at','returncode','stdout','stderr')}))
 raise SystemExit(result.returncode)
if __name__=='__main__':main()
