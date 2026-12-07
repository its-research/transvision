"""Install verified wheels offline into a fresh isolated target, no GPU execution."""
import json,subprocess,shlex,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
REMOTE=r'''
import os,sys,json,hashlib,resource,shutil,subprocess,datetime
from pathlib import Path
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
p=json.load(sys.stdin);base=Path('/home/lbin/rbf-independent-native-20261011');stage=base/'cuda312-torch241-stage';target=base/'cuda312-torch241'
assert p['complete_dependency_closure'];assert not target.exists(),'preserve previous target'
assert shutil.disk_usage(base).free>p['total_expanded_bytes']+10*1024**3
wheels=[]
for name,row in p['wheels'].items():
 path=Path(row['path'])
 if str(path).startswith('/Volumes/'):
  path=stage/path.name
 else:
  assert path.parent==base/'cpu312-torch241/wheels'
 assert path.is_file() and not path.is_symlink() and path.stat().st_size==row['bytes']
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 assert h.hexdigest()==row['sha256'],name
 wheels.append(str(path))
pip=next(s for s in wheels if Path(s).name.startswith('pip-'))
target.mkdir();env=dict(os.environ,PYTHONPATH=pip,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PIP_DISABLE_PIP_VERSION_CHECK='1')
failure=None
try:
 with (target/'installation.log').open('x') as log:
  result=subprocess.run(['/usr/bin/python3','-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(target/'site'),*wheels],env=env,stdout=log,stderr=subprocess.STDOUT,text=True,timeout=300)
 code=result.returncode
except Exception as exc:
 code=124 if isinstance(exc,subprocess.TimeoutExpired) else 1
 failure=dict(type=type(exc).__name__,message=str(exc))
receipt=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),exit_code=code,failure=failure,partial_target_preserved=True,target=str(target/'site'),all_26_wheels_SHA_verified=True,CPU_affinity=sorted(os.sched_getaffinity(0)),address_space_limit_bytes=2147483648,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,existing_environment_changed=False,GPU_probe_executed=False,replay_executed=False,runtime_qualified=False)
(target/'installation-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt));sys.exit(code)
'''
lock=json.loads((R/'CUDA312-complete-environment-lock.json').read_text())
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(lock),text=True,capture_output=True,timeout=600)
(R/'SSH112-CUDA312-installation-stdout.txt').write_text(p.stdout);(R/'SSH112-CUDA312-installation-stderr.txt').write_text(p.stderr)
out=dict(exit_code=p.returncode,installer_sha256=hashlib.sha256(REMOTE.encode()).hexdigest(),lock_sha256=hashlib.sha256((R/'CUDA312-complete-environment-lock.json').read_bytes()).hexdigest(),receipt=json.loads(p.stdout) if p.stdout.strip() else None)
(R/'SSH112-CUDA312-installation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));raise SystemExit(p.returncode)
