"""Execute exactly one explicitly approved transient probe; preserve every result."""
import pathlib,json,hashlib,subprocess,uuid,datetime
root=pathlib.Path(__file__).resolve().parent
spec=json.loads((root/'CUDA-native-checkpoint-parity-UUID-fix-candidate.json').read_text());assert spec['approval_pending'] is False and spec.get('explicit_user_authority')
script=(root/'probe_cuda_native_checkpoint_parity_uuid_visibility.py').read_text();assert hashlib.sha256(script.encode()).hexdigest()==spec['script_sha256']
# Transient stdin code uses already deployed frozen model sources; no source files replaced.
script=script.replace("if __name__=='__main__':main()",'')+'\nimport io\nsys.stdin=io.StringIO('+repr(json.dumps(spec))+')\nmain()\n'
unit='rbf-native-cuda-parity-'+uuid.uuid4().hex[:12]
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','systemd-run','--user','--wait','--pipe','--collect','--unit='+unit,'--property=MemoryMax=2147483648','--property=MemorySwapMax=0','--property=CPUQuota=100%','taskset','-c','0','python3','-']
record={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'unit':unit,'candidate_sha256':hashlib.sha256((root/'CUDA-native-checkpoint-parity-UUID-fix-candidate.json').read_bytes()).hexdigest(),'automatic_retry':False}
try:
 p=subprocess.run(cmd,input=script,text=True,capture_output=True,timeout=150);record.update(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
except subprocess.TimeoutExpired as e:
 record.update(observation_timed_out=True,remote_terminal_state_unproven=True,error=str(e))
with (root/(unit+'.json')).open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record));raise SystemExit(record.get('exit_code',2))
