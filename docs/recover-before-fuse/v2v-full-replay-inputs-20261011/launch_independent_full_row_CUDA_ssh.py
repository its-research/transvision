"""Independent CPU audit after complete CUDA output SHA readback and success."""
import json,subprocess,hashlib,uuid,datetime,sys
from pathlib import Path
root=Path(__file__).resolve().parent;seed=int(sys.argv[1]);assert seed in (1337,2027,3407)
s=json.loads((root/f'seed{seed}-independent-CUDA-numeric-request-template.json').read_text());assert s['ready_to_execute'] is True
# A producer observation timeout cannot satisfy this explicit terminal gate.
records=[json.loads(p.read_text()) for p in root.glob(f'rbf-full-row-cuda-{seed}-*.json')];assert len(records)==1 and records[0].get('exit_code')==0
source=(root/'verify_native_full_row_CUDA.py').read_text();digest=hashlib.sha256(source.encode()).hexdigest();target=Path(s['provenance_source']).parent/'verify_native_full_row_CUDA-v1.py'
setup='''import pathlib,hashlib\np=pathlib.Path(TARGET)\nsource=SOURCE\nassert not p.exists()\nwith p.open('x') as f:f.write(source)\nassert hashlib.sha256(p.read_bytes()).hexdigest()==DIGEST\n'''.replace('TARGET',repr(str(target))).replace('SOURCE',repr(source)).replace('DIGEST',repr(digest))
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3','-'],input=setup,text=True,capture_output=True,timeout=30);assert p.returncode==0,p.stderr
unit='rbf-independent-cuda-'+str(seed)+'-'+uuid.uuid4().hex[:12]
# Run through an independent CPU NumPy interpreter; CUDA invisible and no Torch imports.
code="import os,signal,runpy,sys,io\nos.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')\nsignal.alarm(3600)\nsys.stdin=io.StringIO("+repr(json.dumps(s))+")\nrunpy.run_path("+repr(str(target))+",run_name='__main__')\n"
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','systemd-run','--user','--wait','--pipe','--collect','--unit='+unit,'--property=MemoryMax=2147483648','--property=MemorySwapMax=0','--property=CPUQuota=100%','--property=RuntimeMaxSec=3620','taskset','-c','0','/home/lbin/miniconda3/envs/py38/bin/python','-']
r=dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,verifier_sha256=digest,automatic_retry=False);path=root/(unit+'.json')
with path.open('x') as f:json.dump(r,f,indent=2)
try:
 p=subprocess.run(cmd,input=code,text=True,capture_output=True,timeout=3650);r.update(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
except subprocess.TimeoutExpired as e:r.update(observation_timed_out=True,remote_terminal_state_unproven=True,error=str(e))
path.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));raise SystemExit(r.get('exit_code',2))
