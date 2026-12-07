from pathlib import Path
import json,hashlib,tarfile,requests,datetime
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent;record=P/'publication.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
assert not record.exists(),'Inspect previous attempt; never duplicate'
plan=json.loads((P/'local-package-verification.json').read_bytes());package=P/'inputs.tar';assert sha(package)==plan['sha256']=='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be';assert package.stat().st_size==plan['bytes']==38287360
with tarfile.open(package) as a:assert {m.name:hashlib.sha256(a.extractfile(m).read()).hexdigest() for m in a}==plan['members']
state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'create_requested','sha256':plan['sha256'],'bytes':plan['bytes'],'explicit_publication_authorized':True}
def save():record.write_text(json.dumps(state,indent=2)+'\n')
with record.open('x') as f:json.dump(state,f)
task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher3407 full46 A100 frozen numeric inputs authorized 20261026',task_type=Task.TaskTypes.data_processing);state['task_id']=task.id;save();task.output_uri='http://10.100.34.118:8081';task.upload_artifact('frozen-inputs',artifact_object=str(package),wait_on_upload=True);task.reload();a=task.artifacts['frozen-inputs'];assert a.hash==state['sha256'] and a.size==state['bytes'];state.update(stage='uploaded',url=a.url);save()
h=hashlib.sha256();n=0;dest=P/'inputs-published-readback.tar'
with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,timeout=(20,120),allow_redirects=False) as r:
 assert r.status_code==200;r.raw.decode_content=False
 with dest.open('xb') as f:
  for b in iter(lambda:r.raw.read(4194304),b''):f.write(b);h.update(b);n+=len(b)
assert h.hexdigest()==state['sha256'] and n==state['bytes'];state.update(stage='full_SHA_readback_passed',readback_path=str(dest));save();print(json.dumps({'task':task.id,'stage':state['stage'],'bytes':n}))
