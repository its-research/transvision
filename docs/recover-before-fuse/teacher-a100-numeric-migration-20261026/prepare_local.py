from pathlib import Path
import json,hashlib,tarfile,requests
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
S=Path('/Volumes/Data/test/recover-before-fuse/teacher3407-hotpath-gpu4-7-20261023/report-name-fix/reuse-report-fix')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
probe=Task.get_task(task_id='5a0b6707277c41d592382e9858ea3e76');assert str(probe.status)=='completed'
a=probe.artifacts['resource'];r=requests.get(a.url,headers={"Authorization":"Bearer "+Session().token,"Accept-Encoding":"identity"},timeout=30,allow_redirects=False);r.raise_for_status();assert len(r.content)==a.size and hashlib.sha256(r.content).hexdigest()==a.hash
(P/'probe-resource.json').write_bytes(r.content);(P/'probe-readback.json').write_text(json.dumps({'task':probe.id,'bytes':a.size,'sha256':a.hash,'full_readback':True},indent=2))
m=json.loads((P/'input-manifest.json').read_bytes());tasks={tid:Task.get_task(task_id=tid) for tid in {r['source_task'] for r in m['rows']}};transport={}
for row in m['rows']:
 a=tasks[row['source_task']].artifacts[row['artifact']]
 assert a.size==row['archive_bytes'] and a.hash==row['archive_sha256']
 transport[row['sequence_id']]={'url':a.url,'bytes':a.size,'sha256':a.hash}
(P/'archive-transport.json').write_text(json.dumps(transport,indent=2)+'\n')
runtime=Path('/Volumes/Data/test/recover-before-fuse/teacher3407-authorized-replacement-20261021/full-independent-inputs/runtime-and-references.tar.gz');assert sha(runtime)=='c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
files=[(P/'input-manifest.json','input-manifest.json'),(P/'archive-transport.json','archive-transport.json'),(runtime,'runtime-and-references.tar.gz')]+[(S/n,n) for n in list(m['driver_pins'])+['join_mixed_teacher_numeric.py']]
with tarfile.open(P/'inputs.tar','x') as t:
 for src,name in files:t.add(src,arcname=name,recursive=False)
expected={name:sha(src) for src,name in files}
with tarfile.open(P/'inputs.tar') as t:
 assert {x.name:hashlib.sha256(t.extractfile(x).read()).hexdigest() for x in t}==expected
state={'stage':'local_package_verified_not_published','sha256':sha(P/'inputs.tar'),'bytes':(P/'inputs.tar').stat().st_size,'members':expected,'sequence_archives_registered_sha_verified':46,'target_destination':'http://10.100.34.118:8081','numerical_task_submitted':False}
(P/'local-package-verification.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
