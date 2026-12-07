import json,subprocess,shlex
from pathlib import Path
root=Path(__file__).resolve().parent
s=json.loads((root/'CPU-torch-wheel-source.json').read_text())
code=r'''
import json,sys,os,resource,signal,hashlib,urllib.request,urllib.parse,shutil,subprocess,zipfile,datetime
from pathlib import Path
s=json.load(sys.stdin);os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));signal.alarm(240)
root=Path.home()/'rbf-independent-native-20261011/cpu-torch241';assert not root.exists();assert shutil.disk_usage(root.parent).free>3*1024**3;root.mkdir()
url,digest=s['wheel_url'].split('#sha256=');name=urllib.parse.unquote(url.rsplit('/',1)[1]);wheel=root/name;h=hashlib.sha256();n=0
with urllib.request.urlopen(url,timeout=30) as response,wheel.open('xb') as f:
 while True:
  b=response.read(1024**2)
  if not b:break
  n+=len(b);assert n<=512*1024**2;f.write(b);h.update(b)
assert h.hexdigest()==digest
with zipfile.ZipFile(wheel) as z:assert sum(x.file_size for x in z.infolist())<=1024**3
p=subprocess.run(['/home/lbin/miniconda3/envs/py38/bin/python','-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(root/'site'),str(wheel)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=90)
(root/'installation.log').write_text(p.stdout)
result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),wheel_url=url,wheel_sha256=digest,wheel_bytes=n,returncode=p.returncode,target=str(root/'site'),existing_environment_changed=False,model_load_executed=False,scientific_acceptance=False)
(root/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));assert p.returncode==0
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(s),capture_output=True,text=True,timeout=260)
(root/'CPU-torch-preparation-SSH112.stdout').write_text(p.stdout);(root/'CPU-torch-preparation-SSH112.stderr').write_text(p.stderr)
assert p.returncode==0,p.stderr[-1500:]
v=json.loads(p.stdout);(root/'CPU-torch-preparation-SSH112.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
