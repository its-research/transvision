"""Collect completed native training artifacts for independent validation; never relaunch jobs."""
import argparse,datetime,hashlib,json,shlex,subprocess
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
ROOT=Path(__file__).resolve().parent
REMOTE=r'''
import os,sys,json,hashlib,resource,tarfile,shutil,datetime
from pathlib import Path
from urllib.parse import urlsplit
import requests
s=json.load(sys.stdin);os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
root=Path(s['stage_root']);assert root.parent==Path.home()/'rbf-independent-native-20261011' and not root.is_symlink()
proof=json.loads((root/'stage-receipt.json').read_text());assert proof['seed']==s['seed'] and proof['all_members_verified']
out=root/('checkpoint-'+s['task_id']);out.mkdir();registered=out/'registered';registered.mkdir()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
try:
 assert shutil.disk_usage(root).free>sum(x['bytes'] for x in s['artifacts'].values())+4*1024**3
 for key,a in s['artifacts'].items():
  u=urlsplit(a['url']);assert u.scheme=='http' and u.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
  path=registered/key;n=0;h=hashlib.sha256()
  with requests.get(a['url'],headers={'Authorization':'Bearer '+s['token']},stream=True,timeout=(10,60),allow_redirects=False) as response:
   response.raise_for_status()
   with path.open('xb') as f:
    for b in response.iter_content(1048576):f.write(b);h.update(b);n+=len(b)
  assert n==a['bytes'] and h.hexdigest()==a['sha256']
 recipe=json.loads((registered/'recipe').read_text());assert recipe==s['recipe']
 receipt=json.loads((registered/'receipt').read_text());assert receipt['completed'] and receipt['seed']==s['seed']
 with tarfile.open(registered/'identity-training') as t:
  members=t.getmembers();names=set();total=0
  for m in members:
   p=Path(m.name);assert p.parts[0]=='training' and not p.is_absolute() and '..' not in p.parts and p.as_posix()==m.name and m.name not in names and (m.isdir() or m.isfile());names.add(m.name);total+=m.size
  assert shutil.disk_usage(root).free>total+2*1024**3
  for m in members:
   dest=out/m.name
   if m.isdir():dest.mkdir(parents=True,exist_ok=True)
   else:
    dest.parent.mkdir(parents=True,exist_ok=True)
    with t.extractfile(m) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst,1048576)
 assert sha(out/'training/receipt.json')==s['artifacts']['receipt']['sha256']
 assert sha(out/'training/final/checkpoint.json')==s['artifacts']['checkpoint']['sha256']==receipt['checkpoint_sha256']
 assert sha(out/'training/plan-before-updates.json')==s['artifacts']['plan']['sha256']==receipt['plan_sha256']
 result={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task_id':s['task_id'],'seed':s['seed'],'stage_root':str(root),'training_root':str(out/'training'),'registered_artifacts':s['artifacts'],'all_registered_bytes_independently_read':True,'receipt_checkpoint_plan_archive_bindings_verified':True,'scientific_acceptance':False}
 (out/'independent-byte-readback.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
except BaseException as e:
 (out/'readback-failure.json').write_text(json.dumps({'error_type':type(e).__name__,'error':str(e),'partials_preserved':True})+'\n');raise
'''
def main():
 p=argparse.ArgumentParser();p.add_argument('seed',type=int,choices=[1337,2027,3407]);seed=p.parse_args().seed
 job=json.loads((ROOT/'submission.json').read_bytes())['jobs'][str(seed)];task=Task.get_task(task_id=job['task_id']);required={'identity-training','receipt','checkpoint','plan','recipe','runtime-before-launch'}
 if str(task.status)!='completed' or not required.issubset(task.artifacts):
  result={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task_id':task.id,'status':str(task.status),'artifacts':list(task.artifacts),'readback_started':False};(ROOT/f'seed{seed}-checkpoint-readiness.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
 assert set(task.artifacts)==required,'Unexpected artifacts require investigation'
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==job['recipe']['consumer_sha256']
 assert json.loads(task.get_parameters()['General/recipe'])==job['recipe']
 proofpath=ROOT/f'seed{seed}-checkpoint-SSH112-readback.json';assert not proofpath.exists(),'Prior readback exists; reconcile'
 stage=json.loads((ROOT/f'seed{seed}-independent-input-SSH112-staged.json').read_text());assert stage['all_members_verified']
 artifacts={k:{'url':task.artifacts[k].url,'bytes':task.artifacts[k].size,'sha256':task.artifacts[k].hash} for k in sorted(required)}
 request={'task_id':task.id,'seed':seed,'stage_root':stage['stage_root'],'recipe':job['recipe'],'artifacts':artifacts,'token':Session().token}
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','timeout 1800 python3 -c '+shlex.quote(REMOTE)],input=json.dumps(request),text=True,capture_output=True,timeout=1830)
 if result.returncode:raise RuntimeError(result.stderr[-2000:])
 proof=json.loads(result.stdout)
 with proofpath.open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
 print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
