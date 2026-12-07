"""Authorized two frozen dependency publication; full registered-byte preflight, no GPU launch."""
import datetime, fcntl, hashlib, importlib.util, json, os, re, tempfile
from pathlib import Path
from unittest.mock import patch
from clearml import Task
ROOT=Path(__file__).resolve().parent
TRANSPORT=ROOT.parent/'v2v-native-training-3090-transport-candidate-20261011'
spec=importlib.util.spec_from_file_location('consumer',TRANSPORT/'native_identity_v2_transport_candidate.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
def save(p,v):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str)+'\n');q.replace(p)
class BeforeGPU(Exception): pass
class LocalHarness:
 def __init__(self,recipe):self.recipe=recipe
 def get_parameters(self):return {'General/recipe':c.canonical(self.recipe).decode(),'General/recipe_sha256':hashlib.sha256(c.canonical(self.recipe)).hexdigest()}
 def upload_artifact(self,*args,**kwargs):return True

def main():
 with (ROOT/'publication.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  journal=ROOT/'publication.json';assert not journal.exists(),'Reconcile previous publication; do not duplicate'
  state=dict(authority='2026-10-11 user: 批准补齐依赖并按门槛重跑',jobs={},scientific_acceptance=False)
  save(journal,state)
  originals=json.loads((TRANSPORT/'candidate-recipes.json').read_bytes())['jobs']
  for job in json.loads((ROOT/'local-candidate-packages.json').read_bytes())['jobs']:
   seed=job['seed'];path=Path(job['candidate_path']);assert path.stat().st_size==job['candidate_bytes'] and c.sha(path)==job['candidate_sha256']
   name=f'V2V native frozen dependency repaired input seed{seed} '+job['candidate_sha256'][:16]
   project='Thesis/Recover-Before-Fuse/Inputs'
   assert not Task.get_tasks(project_name=project,task_name='^'+re.escape(name)+'$')
   item=dict(name=name,status='creation_intent');state['jobs'][str(seed)]=item;save(journal,state)
   t=Task.create(project_name=project,task_name=name,task_type=Task.TaskTypes.data_processing,detect_repository=False,packages=False,add_task_init_call=False)
   item.update(task_id=t.id,status='created');save(journal,state)
   t.output_uri='http://10.100.34.118:8081'
   t.set_parameters(dict(seed=seed,bundle_sha256=job['candidate_sha256'],original_sources_unchanged=True,added_frozen_dependencies='paper_protocol.py,paper_evaluation_policy.py',scientific_acceptance=False))
   t.mark_started(force=True)
   assert t.upload_artifact('input-bundle',artifact_object=path,wait_on_upload=True,retries=0)
   t.mark_completed(force=True);t.reload();assert str(t.status)=='completed'
   a=t.artifacts['input-bundle'];assert a.hash==job['candidate_sha256'] and a.size==job['candidate_bytes']
   assert a.url.startswith('http://10.100.34.118:8081/')
   item.update(status='completed',url=a.url,sha256=a.hash,bytes=a.size);save(journal,state)
   original=next(j for j in originals if j['seed']==seed)
   recipe=dict(original['recipe']);recipe.pop('input_transport',None)
   recipe.update(input_bundle=dict(task=t.id,key='input-bundle',bytes=a.size,sha256=a.hash),bundle_plan_sha256=job['bundle_plan_sha256'],semantic_training_identity=job['semantic_training_identity'])
   # Physical admission is deliberately stubbed only in this local preflight. It is required live at dispatch.
   recipe['cloud_input_admission_sha256']='LOCAL_PREFLIGHT_PENDING';harness=LocalHarness(recipe)
   prior=Path.cwd()
   with tempfile.TemporaryDirectory(prefix=f'rbf-cloud-input-{seed}-') as tmp:
    os.chdir(tmp)
    try:
     with patch.object(Task,'init',return_value=harness),patch.object(c,'physical_runtime',side_effect=BeforeGPU('intentional stop before physical GPU check and training')):
      try:c.main()
      except BeforeGPU:pass
      else:raise AssertionError('GPU boundary not reached')
     inputs=Path('v2v4real-native-joint-identity/inputs')
     for name,h in job['unchanged_members'].items():assert c.sha(inputs/name)==h,name
     plan=json.loads((inputs/'bundle-plan.json').read_bytes());semantic=plan['semantic']
     assert len(semantic['source_sha256'])==29
     diagnosis=json.loads((ROOT/'dependency-diagnosis.json').read_bytes())
     for name,dep in diagnosis['added_dependencies'].items():assert c.sha(inputs/'source'/name)==dep['sha256']
     proof=dict(kind='registered_native_dependency_repair_full_byte_member_consumer_preflight_v1',checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=seed,input_bundle=recipe['input_bundle'],registered_url=a.url,semantic_training_identity=recipe['semantic_training_identity'],bundle_plan_sha256=recipe['bundle_plan_sha256'],consumer_sha256=c.sha(c.__file__),original_data_and_27_sources_byte_identical=True,source_closure_module_count=29,added_dependencies=diagnosis['added_dependencies'],all_registered_bytes_and_members_verified=True,consumer_checks_passed_through_pre_GPU_boundary=True,physical_runtime_checked=False,Task_init_and_artifact_upload_stubbed=True,fetch_and_archive_semantic_member_checks_unmodified=True,CUDA_branch_state_or_priority_source_included=False,scientific_acceptance=False)
    finally:os.chdir(prior)
   proofpath=ROOT/f'seed{seed}-registered-input-readback.json';save(proofpath,proof)
   recipe['cloud_input_admission_sha256']=c.sha(proofpath)
   item.update(readback_sha256=c.sha(proofpath),recipe=recipe,recipe_sha256=hashlib.sha256(c.canonical(recipe)).hexdigest(),status='published_and_independently_read_back');save(journal,state)
   print(json.dumps(dict(seed=seed,input_owner=t.id,registered_bytes=a.size,consumer_pre_GPU_checks_passed=True)),flush=True)
if __name__=='__main__':main()
