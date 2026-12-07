"""One foreground read-only wait on the existing container; never a scheduler."""
from pathlib import Path
import datetime,json,shlex,subprocess,os
HERE=Path(__file__).resolve().parent
REMOTE=r'''
import json,subprocess,time
name='rbf-original1337-first0055-cache-numeric-20261030-numeric'
expected='86fac7d7b83da4b7be077dfb46c56f8c5fbb0bda614029e62a6f7471a9dcd561'
d=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
assert d['Id']==expected and d['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert '/job/run_first0055_complete_cache_candidate.py' in d['Args']
assert '93160a8e5c0de82a15f474683f742ff2aa7f390da2b6bda49320e546a87c8c98' in d['Args']
print(json.dumps(dict(phase='existing_container_wait_begin',at=time.time(),container_ID=expected,state=d['State'],signals_sent=False,task_changes=0)),flush=True)
r=subprocess.run(['docker','wait',expected],capture_output=True,text=True)
print(json.dumps(dict(phase='existing_container_wait_return',at=time.time(),container_ID=expected,actual_docker_wait_command_exit_code=r.returncode,container_exit_code_text=r.stdout.strip(),stderr=r.stderr,does_not_prove_numerical_acceptance=True,task_changes=0)),flush=True)
assert r.returncode==0
'''
def main():
 record=HERE/'existing0055-exit-wait.jsonl';error=HERE/'existing0055-exit-wait.stderr.log'
 with record.open('x') as output,error.open('x') as errors:
  row=dict(phase='local_readonly_observer_start',at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),scope='one existing0055container exit wait only; no timer, experiment launch, retry, stop or resource changes')
  output.write(json.dumps(row)+'\n');output.flush();print(json.dumps(row),flush=True)
  command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)]
  proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors,text=True)
  for line in proc.stdout:
   value=json.loads(line);output.write(json.dumps(value)+'\n');output.flush();print(json.dumps(value),flush=True)
  code=proc.wait();row=dict(phase='local_readonly_observer_end',at=datetime.datetime.now().astimezone().isoformat(),actual_SSH_exit_code=code,automatic_retry=False)
  output.write(json.dumps(row)+'\n');output.flush();print(json.dumps(row),flush=True)
  assert code==0,'Observation ended; inspect same actual container, never infer experiment failure or restart'
if __name__=='__main__':main()
