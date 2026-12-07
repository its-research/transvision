"""Offline isolated installation of prehashed public wheels; no model execution."""
import os,json,hashlib,tarfile,zipfile,subprocess,resource,shutil,datetime
from pathlib import Path
base=Path.home()/'rbf-independent-native-20261011';archive=base/'rbf-cpu312-wheels.tar';root=base/'cpu312-torch241';assert not root.exists();assert shutil.disk_usage(base).free>3*1024**3
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));root.mkdir();w=root/'wheels';w.mkdir()
with tarfile.open(archive) as t:
 members=t.getmembers();assert len(members)==14 and len({x.name for x in members})==14
 for x in members:assert x.isfile() and Path(x.name).name==x.name
 assert sum(x.size for x in members)<512*1024**2
 for x in members:
  with t.extractfile(x) as inp,(w/x.name).open('xb') as out:shutil.copyfileobj(inp,out)
m=json.loads((w/'manifest.json').read_text());assert set(m['wheels'])=={p.name for p in w.glob('*.whl')}
for name,d in m['wheels'].items():
 p=w/name;assert p.stat().st_size==d['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==d['sha256']
assert m['wheels']['torch-2.4.1+cpu-cp312-cp312-linux_x86_64.whl']['sha256']=='8800deef0026011d502c0c256cc4b67d002347f63c3a38cd8e45f1f445c61364'
expanded=0
for p in w.glob('*.whl'):
 with zipfile.ZipFile(p) as z:expanded+=sum(x.file_size for x in z.infolist())
assert expanded==m['expanded_bytes'] and expanded<1024**3
env=dict(os.environ,PYTHONPATH=str(w/'pip-24.3.1-py3-none-any.whl'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PIP_DISABLE_PIP_VERSION_CHECK='1')
p=subprocess.run(['/usr/bin/python3','-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(root/'site'),*[str(x) for x in sorted(w.glob('*.whl'))]],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
(root/'installation.log').write_text(p.stdout)
v=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),returncode=p.returncode,wheel_count=13,all_wheel_bytes_SHA_verified=True,expanded_bytes=expanded,target=str(root/'site'),CPU_affinity=sorted(os.sched_getaffinity(0)),address_space_limit_bytes=2147483648,existing_environments_changed=False,model_loaded=False)
(root/'installation-receipt.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v));assert p.returncode==0
