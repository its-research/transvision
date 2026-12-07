"""Read only: save current original logs and small audit receipts with full SHA."""
import base64,datetime,hashlib,json,shlex,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
CODE=r'''
import base64,datetime,hashlib,json,subprocess
from pathlib import Path
r=Path('/home/lbin/rbf-forest2027-full-semantics-20261022');files={}
paths=[r/n for n in ('harness.log','shared-resource-admission.json','shared-resource-terminal.json','supervision/input-admission.json','supervision/container.log','supervision/policy.json','supervision/supervisor-terminal.json','output/eta.jsonl','output/resource-observation.json','output/terminal.json','output/result.json','output/cohort-coverage.json')]
paths+=list((r/'output').glob('rank*-*.json'))
for p in paths:
 if p.exists():
  b=p.read_bytes();assert len(b)<80*1024*1024
  files[str(p.relative_to(r))]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())
cid=(r/'supervision/owned-container-id').read_text().strip();c=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert c['Id']==cid and c['Name']=='/'+r.name
scratch=[p for p in (r/'output').glob('rank*-scratch/**/*') if p.is_file()]
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),container_id=cid,state=c['State'],files=files,scratch_files=len(scratch),scratch_bytes=sum(p.stat().st_size for p in scratch),scientific_acceptance=False)))
'''
proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(CODE)],text=True,capture_output=True,timeout=60)
assert proc.returncode==0,proc.stderr
value=json.loads(proc.stdout)
for v in value['files'].values():
 b=base64.b64decode(v['base64'],validate=True);assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256']
stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S');path=HERE/('full-semantic-live-readback-'+stamp+'.json')
with path.open('x') as f:json.dump(value,f,indent=2)
def raw(n):return base64.b64decode(value['files'][n]['base64']).decode() if n in value['files'] else ''
rows=[json.loads(x)['record'] for x in raw('output/eta.jsonl').splitlines()]
print(json.dumps(dict(at=value['at'],state=value['state'],scratch_files=value['scratch_files'],scratch_bytes=value['scratch_bytes'],log_tail=raw('supervision/container.log')[-3500:],latest_stages=rows[-6:],receipt=str(path)),ensure_ascii=False))
