"""One explicitly approved CPU-only memory probe; never retry after timeout."""
import pathlib,json,hashlib,subprocess,uuid,datetime,sys
root=pathlib.Path(__file__).resolve().parent
seed=int(sys.argv[1]);assert seed in (1337,2027,3407)
path=root/f'seed{seed}-batch-cache-memory-probe-request.json';spec=json.loads(path.read_text())
assert spec['approval_pending'] is False and spec['explicit_user_authority']
script=(root/'probe_full_row_shard_memory_batch_cache_candidate.py').read_text();assert hashlib.sha256(script.encode()).hexdigest()==spec['probe_sha256']
script=script.replace("if __name__=='__main__':main(json.load(sys.stdin))",'')+'\nmain('+repr(spec)+')\n'
unit='rbf-batch-cache-memory-'+str(seed)+'-'+uuid.uuid4().hex[:12]
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','systemd-run','--user','--wait','--pipe','--collect','--unit='+unit,'--property=MemoryMax=2147483648','--property=MemorySwapMax=0','--property=CPUQuota=100%','--property=RuntimeMaxSec=920','taskset','-c','0','python3','-']
record=dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,request_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),automatic_retry=False,GPU_forward=False)
# Write unit identity before dispatch, so timeout can be inspected without resubmission.
record_path=root/(unit+'.json')
with record_path.open('x') as f:json.dump(record,f,indent=2)
try:
 p=subprocess.run(cmd,input=script,text=True,capture_output=True,timeout=950);record.update(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
except subprocess.TimeoutExpired as e:
 record.update(observation_timed_out=True,remote_terminal_state_unproven=True,error=str(e))
record_path.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record));raise SystemExit(record.get('exit_code',2))
