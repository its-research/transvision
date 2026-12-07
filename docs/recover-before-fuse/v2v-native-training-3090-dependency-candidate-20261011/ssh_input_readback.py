"""Independent full bytes/members via explicitly authorized SSH112; bounded CPU only."""
import argparse,datetime,hashlib,json,shlex,subprocess,tarfile
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
ROOT=Path(__file__).resolve().parent
T=ROOT.parent/'v2v-native-training-3090-transport-candidate-20261011'
REMOTE=r'''
import hashlib,json,os,resource,shutil,sys,tarfile,tempfile,types,importlib.util
from pathlib import Path
from urllib.parse import urlsplit
import requests
s=json.load(sys.stdin);os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['NVIDIA_VISIBLE_DEVICES']='none'
allowed=os.sched_getaffinity(0);os.sched_setaffinity(0,{min(allowed)});resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3));resource.setrlimit(resource.RLIMIT_CPU,(600,600))
assert urlsplit(s['url']).netloc=='10.100.34.118:8081' and urlsplit(s['url']).scheme=='http'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
class Boundary(Exception):pass
with tempfile.TemporaryDirectory(prefix='rbf-independent-input-') as tmp:
 os.chdir(tmp);archive=Path('registered.tar.gz');h=hashlib.sha256();n=0
 with requests.get(s['url'],headers={'Authorization':'Bearer '+s.pop('token')},stream=True,timeout=(10,60),allow_redirects=False) as r:
  r.raise_for_status()
  with archive.open('xb') as f:
   for b in r.iter_content(1024**2):h.update(b);n+=len(b);f.write(b)
 assert n==s['bytes'] and h.hexdigest()==s['sha256']
 members={}
 with tarfile.open(archive) as a:
  for m in a:
   assert m.isfile() and m.name not in members and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
   hh=hashlib.sha256()
   with a.extractfile(m) as f:
    for b in iter(lambda:f.read(1024**2),b''):hh.update(b)
   members[m.name]=hh.hexdigest()
 assert members==s['expected_members']
 source=Path('consumer.py');source.write_text(s['consumer_source']);assert sha(source)==s['recipe']['consumer_sha256']
 class FakeTask:
  @classmethod
  def init(cls,**kwargs):return cls()
  def get_parameters(self):
   v=json.dumps(s['recipe'],sort_keys=True,separators=(',',':'),allow_nan=False)
   return {'General/recipe':v,'General/recipe_sha256':hashlib.sha256(v.encode()).hexdigest()}
  def upload_artifact(self,*args,**kwargs):return True
 cm=types.ModuleType('clearml');cm.Task=FakeTask
 sm=types.ModuleType('clearml.backend_api.session');sm.Session=types.SimpleNamespace(get_files_server_host=lambda:'http://10.100.34.118:8081')
 sys.modules['clearml']=cm;sys.modules['clearml.backend_api']=types.ModuleType('clearml.backend_api');sys.modules['clearml.backend_api.session']=sm
 spec=importlib.util.spec_from_file_location('consumer',source);c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
 def local_fetch(sp,p,transport=None):
  assert sp['sha256']==sha(archive) and sp['bytes']==archive.stat().st_size
  shutil.copyfile(archive,p)
 def before_gpu(world):raise Boundary()
 c.fetch=local_fetch;c.physical_runtime=before_gpu
 try:c.main()
 except Boundary:pass
 else:raise AssertionError('GPU boundary not reached')
 print(json.dumps(dict(registered_bytes=n,registered_sha256=h.hexdigest(),all_registered_bytes_and_members_verified=True,member_count=len(members),consumer_checks_passed_through_pre_GPU_boundary=True,physical_runtime_checked=False,CPU_affinity=sorted(os.sched_getaffinity(0)),address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,Task_init_and_artifact_upload_stubbed=True,fetch_performed_separately_against_registered_URI=True,scientific_acceptance=False)))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('seed',type=int,choices=[1337,2027,3407]);seed=ap.parse_args().seed
 journal=json.loads((ROOT/'publication.json').read_bytes());pub=journal['jobs'][str(seed)]
 t=Task.get_task(task_id=pub['task_id']);assert str(t.status)=='completed'
 a=t.artifacts['input-bundle'];job=next(j for j in json.loads((ROOT/'local-candidate-packages.json').read_bytes())['jobs'] if j['seed']==seed)
 assert a.hash==job['candidate_sha256'] and a.size==job['candidate_bytes']
 expected=dict(job['unchanged_members'])
 with tarfile.open(job['candidate_path']) as f:
  for name in ['bundle-plan.json','training-source-closure.json','source/transvision/models/event_track_v2x/paper_protocol.py','source/transvision/models/event_track_v2x/paper_evaluation_policy.py']:
   expected[name]=hashlib.sha256(f.extractfile(name).read()).hexdigest()
 original=next(j for j in json.loads((T/'candidate-recipes.json').read_bytes())['jobs'] if j['seed']==seed)
 recipe=dict(original['recipe']);recipe.pop('input_transport',None);recipe.update(input_bundle=dict(task=t.id,key='input-bundle',bytes=a.size,sha256=a.hash),bundle_plan_sha256=job['bundle_plan_sha256'],semantic_training_identity=job['semantic_training_identity'],cloud_input_admission_sha256='SSH_READBACK_PENDING')
 request=dict(url=a.url,token=Session().token,bytes=a.size,sha256=a.hash,expected_members=expected,consumer_source=(T/'native_identity_v2_transport_candidate.py').read_text(),recipe=recipe)
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','timeout 900 python3 -c '+shlex.quote(REMOTE)],input=json.dumps(request),text=True,capture_output=True,timeout=930)
 if result.returncode:raise RuntimeError('SSH readback failed: '+result.stderr[-3000:])
 proof=json.loads(result.stdout);proof.update(kind='registered_native_dependency_repair_full_byte_member_consumer_preflight_v1',checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=seed,host='10.100.35.112',input_bundle=recipe['input_bundle'],registered_url=a.url,semantic_training_identity=recipe['semantic_training_identity'],bundle_plan_sha256=recipe['bundle_plan_sha256'],consumer_sha256=recipe['consumer_sha256'],original_data_and_27_sources_byte_identical=True,source_closure_module_count=29,CUDA_branch_state_or_priority_source_included=False)
 path=ROOT/f'seed{seed}-ssh-registered-input-readback.json'
 with path.open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
 recipe['cloud_input_admission_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
 out=ROOT/'ssh-admitted-inputs.json';v=json.loads(out.read_bytes()) if out.exists() else {'jobs':{}}
 v['jobs'][str(seed)]=dict(status='published_and_independently_read_back',recipe=recipe,recipe_sha256=hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),readback_sha256=recipe['cloud_input_admission_sha256'],proof_file=path.name)
 out.write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
