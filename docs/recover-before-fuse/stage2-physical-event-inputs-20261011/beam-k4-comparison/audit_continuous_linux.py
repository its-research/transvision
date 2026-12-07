"""Read-only independent audit in producer's NumPy runtime, preserving production bytes."""
from pathlib import Path
import json,subprocess,hashlib
r=Path(__file__).resolve().parent;b=r/'full-readback-f1f4c1ede3264cc0834e0e14bb5fb844'
s=(r/'audit_continuous_states.py').read_text()
start=s.index('R=Path(__file__)');end=s.index('cfg=json.loads')
manifest=json.loads((b/'independent-byte-readback.json').read_bytes())['metadata']['manifest']['files']
replacement="R=Path('/home/lbin/rbf-independent-native-20261011/physical-event-beam-k4-f1f4c1ede3264cc0834e0e14bb5fb844')\ncanonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()\nsha=lambda x:hashlib.sha256(x).hexdigest()\nMANIFEST="+repr(manifest)+"\nfor name,spec in MANIFEST.items():\n b=(R/name).read_bytes();assert len(b)==spec['bytes'] and sha(b)==spec['sha256']\n"
s=s[:start]+replacement+s[end:]
s=s.replace("sha(Path(__file__).read_bytes())",repr(hashlib.sha256((r/'audit_continuous_states.py').read_bytes()).hexdigest()))
s=s.replace("(R/'independent-continuous-state-admission.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='branch_hash_mismatches'},indent=2))","print(json.dumps(result))")
bootstrap="import os,sys,resource\nos.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));os.environ['CUDA_VISIBLE_DEVICES']=''\nfor k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'\nsys.dont_write_bytecode=True;sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cpu312-torch241/site')\n"
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=bootstrap+s,text=True,capture_output=True)
if p.returncode:print(p.stderr);raise SystemExit(p.returncode)
d=json.loads(p.stdout);d['full94_remote_bytes_rechecked']=True;d['runtime']='same Linux NumPy runtime; independent reader only, no production imports';d['launcher_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(b/'independent-continuous-linux-state-admission.json').write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='branch_hash_mismatches'},indent=2))
