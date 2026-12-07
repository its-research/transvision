"""Stage byte-bound native input for independent CPU validation on authorized SSH112."""
import argparse,hashlib,json,shlex,subprocess,tarfile,datetime
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
ROOT=Path(__file__).resolve().parent
REMOTE=r'''
import json,os,sys,resource,hashlib,tarfile,shutil,datetime
from pathlib import Path
from urllib.parse import urlsplit
import requests
s=json.load(sys.stdin);os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));resource.setrlimit(resource.RLIMIT_CPU,(600,600))
assert urlsplit(s['url']).netloc=='10.100.34.118:8081' and urlsplit(s['url']).scheme=='http'
root=Path.home()/'rbf-independent-native-20261011';root.mkdir(exist_ok=True);assert not root.is_symlink()
assert shutil.disk_usage(root).free>8*1024**3
mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines());assert int(mem['MemAvailable'].split()[0])>3*1024**2
out=root/('seed'+str(s['seed'])+'-input-'+s['sha256'][:12]);out.mkdir();archive=out/'registered-input.tar.gz';h=hashlib.sha256();n=0
try:
 with requests.get(s['url'],headers={'Authorization':'Bearer '+s.pop('token')},stream=True,timeout=(10,60),allow_redirects=False) as response:
  response.raise_for_status()
  with archive.open('xb') as f:
   for block in response.iter_content(1024**2):f.write(block);h.update(block);n+=len(block)
 assert n==s['bytes'] and h.hexdigest()==s['sha256']
 inputs=out/'inputs';inputs.mkdir();members={}
 with tarfile.open(archive) as a:
  for m in a:
   p=Path(m.name);assert m.isfile() and not p.is_absolute() and '..' not in p.parts and p.as_posix()==m.name and m.name not in members
   assert m.name in s['members'];dest=inputs/p;dest.parent.mkdir(parents=True,exist_ok=True);hh=hashlib.sha256()
   with a.extractfile(m) as src,dest.open('xb') as dst:
    for block in iter(lambda:src.read(1024**2),b''):dst.write(block);hh.update(block)
   members[m.name]=hh.hexdigest();assert members[m.name]==s['members'][m.name]
 assert members==s['members']
 toolsdir=out/'independent-tools';toolsdir.mkdir()
 for name,item in s['tools'].items():
  assert name in ('verify_native_checkpoint_relocated.py','reference.py');raw=item['source'].encode();assert hashlib.sha256(raw).hexdigest()==item['sha256'];(toolsdir/name).write_bytes(raw)
 proof={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seed':s['seed'],'stage_root':str(out),'archive_sha256':h.hexdigest(),'archive_bytes':n,'all_members_verified':True,'member_count':len(members),'members':members,'tool_sha256':{k:v['sha256'] for k,v in s['tools'].items()},'CPU_affinity':sorted(os.sched_getaffinity(0)),'address_space_limit_bytes':2147483648,'CUDA_disabled':True,'scientific_acceptance':False}
 (out/'stage-receipt.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
except BaseException as e:
 (out/'staging-failure.json').write_text(json.dumps({'error_type':type(e).__name__,'error':str(e),'partials_preserved':True})+'\n');raise
'''
def main():
 p=argparse.ArgumentParser();p.add_argument('seed',type=int,choices=[1337,2027,3407]);seed=p.parse_args().seed
 proofpath=ROOT/f'seed{seed}-independent-input-SSH112-staged.json';assert not proofpath.exists(),'Prior staging exists; reconcile, do not overwrite'
 admitted=json.loads((ROOT/'ssh-admitted-inputs.json').read_bytes())['jobs'][str(seed)];recipe=admitted['recipe'];owner=Task.get_task(task_id=recipe['input_bundle']['task']);a=owner.artifacts['input-bundle'];assert str(owner.status)=='completed' and a.hash==recipe['input_bundle']['sha256'] and a.size==recipe['input_bundle']['bytes']
 members={}
 with tarfile.open(f'/private/tmp/rbf-native-dependency-repair-20261011/seed{seed}-input-bundle.tar.gz') as t:
  for m in t:assert m.isfile();members[m.name]=hashlib.sha256(t.extractfile(m).read()).hexdigest()
 paths={'verify_native_checkpoint_relocated.py':ROOT/'verify_native_checkpoint_relocated.py','reference.py':Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-joint-identity-full-independent-numpy-v1-20261001/verify.py')}
 tools={n:{'source':v.read_text(),'sha256':hashlib.sha256(v.read_bytes()).hexdigest()} for n,v in paths.items()};assert tools['reference.py']['sha256']=='cb86ff0ef14d78f75bc15de78683e7d2888310ae995e6447f70cbf41f15d0cf4'
 request={'seed':seed,'url':a.url,'sha256':a.hash,'bytes':a.size,'token':Session().token,'members':members,'tools':tools}
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','timeout 900 python3 -c '+shlex.quote(REMOTE)],input=json.dumps(request),text=True,capture_output=True,timeout=930)
 if result.returncode:raise RuntimeError(result.stderr[-2000:])
 proof=json.loads(result.stdout);proof['input_task']=owner.id;proof['registered_url']=a.url
 with proofpath.open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in proof.items() if k!='members'}),flush=True)
if __name__=='__main__':main()
