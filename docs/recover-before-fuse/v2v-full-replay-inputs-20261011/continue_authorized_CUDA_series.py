"""Continue the explicitly approved serial CUDA audits; never retry failures."""
import datetime,json,subprocess,sys,time
from pathlib import Path

root=Path(__file__).resolve().parent
status=root/'authorized-CUDA-series-current.json'
def save(stage,seed,**extra):
 result=dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,seed=seed,automatic_retry=False,**extra)
 status.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result),flush=True)
def run(script,seed):
 p=subprocess.run([sys.executable,str(root/script),str(seed)],text=True,capture_output=True)
 if p.returncode:
  save('stopped_on_failure',seed,script=script,exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
  raise SystemExit(p.returncode)
 print(p.stdout,flush=True)

# The first producer succeeded and its already-running independent audit is
# observed through its original terminal record, not launched a second time.
records=list(root.glob('rbf-independent-cuda-1337-*.json'))
assert len(records)==1
save('waiting_for_existing_independent_audit',1337)
deadline=time.monotonic()+3700
while True:
 r=json.loads(records[0].read_text())
 if 'exit_code' in r:
  if r['exit_code']!=0:
   save('stopped_on_failure',1337,record=str(records[0]),exit_code=r['exit_code'])
   raise SystemExit(r['exit_code'])
  break
 if r.get('observation_timed_out') or time.monotonic()>deadline:
  save('stopped_terminal_unproven',1337,record=str(records[0]))
  raise SystemExit(2)
 time.sleep(5)
run('read_independent_CUDA_acceptance_ssh.py',1337)
save('independently_accepted',1337)
for seed in (2027,3407):
 assert not list(root.glob(f'rbf-full-row-cuda-{seed}-*.json'))
 save('CUDA_forward',seed)
 run('launch_native_full_row_CUDA_candidate.py',seed)
 run('read_full_row_CUDA_outputs_ssh.py',seed)
 save('independent_float64_audit',seed)
 run('launch_independent_full_row_CUDA_ssh.py',seed)
 run('read_independent_CUDA_acceptance_ssh.py',seed)
 save('independently_accepted',seed)
save('three_seed_real_row_CUDA_accepted',None,rows=2364754,full_forest_replay_accepted=False)
