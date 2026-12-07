from pathlib import Path
import hashlib,json,tarfile,io,datetime
from clearml import Task
from clearml.backend_api.session import Session
import requests
P=Path(__file__).resolve().parent
OLD='36eaa02cf66240819b4d9c85a605be73';PRESERVE='abc0dfb339b84754a8cbe8fe216ccc67'
def sha(b):return hashlib.sha256(b).hexdigest()
def readback(t,key):
 a=t.artifacts[key]
 with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),timeout=(15,120),stream=True,allow_redirects=False) as r:
  r.raise_for_status();r.raw.decode_content=False;b=r.raw.read()
 assert len(b)==a.size and sha(b)==a.hash
 return b,dict(bytes=len(b),sha256=sha(b))
def main():
 assert not (P/'replacement-submission.json').exists()
 preservation=Task.get_task(task_id=PRESERVE);assert str(preservation.status)=='completed'
 b,spec=readback(preservation,'preserved-reports');(P/'preserved-reports.tar.gz').write_bytes(b)
 records=[]
 with tarfile.open(fileobj=io.BytesIO(b)) as t:
  for m in t:
   v=t.extractfile(m).read();r=dict(name=m.name,bytes=len(v),sha256=sha(v));records.append(r)
   if m.name=='verification/independent-full-factor-verification.json':
    factors=json.loads(v);assert factors['full_46_sequence_factor_parity'] and len(factors['sequences'])==46
   if m.name.startswith('verification/semantic-') and '/' not in m.name[len('verification/'):]:
    v=json.loads(v);assert v['all_five_frozen_oracles_returned'];assert v['fresh_state']['atol']==v['fresh_state']['rtol']==1e-8
 (P/'preservation-readback.json').write_text(json.dumps(dict(task=PRESERVE,archive=spec,files=records,full_byte_readback=True),indent=2))
 names=['original_oracle.py','optimized_fresh.py','integration.py'];pins={n:sha((P/n).read_bytes()) for n in names}
 bundle=P/'optimized-bundle.tar.gz'
 with tarfile.open(bundle,'w:gz') as tar:
  for n in names:tar.add(P/n,arcname=n)
 old=Task.get_task(task_id=OLD)
 plan=json.loads(old.get_parameters()['General/plan']);plan.update(runner_sha256=sha((P/'run_optimized_entry.py').read_bytes()),optimized_bundle=dict(bytes=bundle.stat().st_size,sha256=sha(bundle.read_bytes())),optimized_sources=pins,preservation_task=PRESERVE,preserved_reports=spec,minimum_available_memory_bytes=max(plan['minimum_available_memory_bytes'],16*1024**3))
 task=Task.clone(old,name='full46 independent audit optimized fresh-state 8 processes 20261021')
 state=dict(task_id=task.id,status='created',old_task=OLD,preservation_task=PRESERVE,teacher_untouched=True,production_untouched=True,plan=plan,created_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (P/'replacement-submission.json').write_text(json.dumps(state,indent=2))
 script=old.data.script.to_dict();script.update(diff=(P/'run_optimized_entry.py').read_text(),entry_point='run_optimized_entry.py',repository='',working_dir='.')
 r=Session().send_request('tasks','edit',json={'task':task.id,'script':script});r.raise_for_status();assert r.json()['meta']['result_code']==200
 task.set_parameters({'General/plan':json.dumps(plan,sort_keys=True)})
 task.set_tags(['CPU-only','8-process-independent-fresh-recompute','preserve-teacher','user-authorized-replacement'])
 assert task.upload_artifact('optimized-bundle',artifact_object=bundle,wait_on_upload=True)
 task.reload();readback(task,'optimized-bundle');readback(task,'full-output-job')
 assert task.data.script.diff==(P/'run_optimized_entry.py').read_text()
 assert task.data.to_dict()['container']==old.data.to_dict()['container']
 state.update(prepared_and_read_back=True);(P/'replacement-submission.json').write_text(json.dumps(state,indent=2))
 print(json.dumps({'replacement':task.id,'old_status':str(old.status),'preserved_files':len(records),'prepared':True}))
if __name__=='__main__':main()
