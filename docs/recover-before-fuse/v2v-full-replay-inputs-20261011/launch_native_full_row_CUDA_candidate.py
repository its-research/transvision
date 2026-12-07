"""Dispatch one explicitly approved all-row CUDA candidate; no auto retry."""
import pathlib,json,hashlib,subprocess,uuid,datetime,sys
root=pathlib.Path(__file__).resolve().parent;seed=int(sys.argv[1]);assert seed in (1337,2027,3407)
path=root/f'seed{seed}-full-real-row-CUDA-batch-cache-request.json';spec=json.loads(path.read_text())
assert spec['approval_pending'] is False and spec['explicit_user_authority']
assert spec['CPU_memory_precheck_passed'] is True
source=(root/'produce_native_full_row_CUDA_batch_cache_candidate.py').read_text();assert hashlib.sha256(source.encode()).hexdigest()==spec['producer_sha256']
unit='rbf-full-row-cuda-'+str(seed)+'-'+uuid.uuid4().hex[:12]
source=source.replace("if __name__=='__main__':main(json.load(sys.stdin))",'')+'\nimport signal\nsignal.alarm(3600)\nmain('+repr(spec)+')\n'
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','systemd-run','--user','--wait','--pipe','--collect','--unit='+unit,'--property=MemoryMax=2147483648','--property=MemorySwapMax=0','--property=CPUQuota=100%','--property=RuntimeMaxSec=3620','taskset','-c','0','python3','-']
r=dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,request_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),automatic_retry=False)
record=root/(unit+'.json')
with record.open('x') as f:json.dump(r,f,indent=2)
try:
 p=subprocess.run(cmd,input=source,text=True,capture_output=True,timeout=3650);r.update(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
except subprocess.TimeoutExpired as e:r.update(observation_timed_out=True,remote_terminal_state_unproven=True,error=str(e))
record.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));raise SystemExit(r.get('exit_code',2))
