"""Bounded owned-container CPU/log observation; no signals or experiment changes."""
from pathlib import Path
import datetime,hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent
REMOTE=r'''
from pathlib import Path
import datetime,json,subprocess,time,os
CID='2a49135a9a5efcc5076844fb79af48774b80207fb8026561dd38dfa9ffa08403'
PID=422191
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
START='2026-10-31T01:31:03.618388814Z'
def state():
 a=json.loads(subprocess.check_output(['docker','inspect',CID],text=True))[0]
 assert a['Id']==CID and a['Image']==IMAGE and a['State']['StartedAt']==START
 assert not a['State']['Running'] or a['State']['Pid']==PID
 return a['State']
def sample():
 t=time.monotonic();s=(Path('/proc')/str(PID)/'stat').read_text();v=s[s.rfind(')')+2:].split();hz=os.sysconf('SC_CLK_TCK')
 status=(Path('/proc')/str(PID)/'status').read_text().splitlines()
 return dict(at=datetime.datetime.now().astimezone().isoformat(),monotonic=t,start_ticks=int(v[19]),CPU_seconds=(int(v[11])+int(v[12]))/hz,process_state=v[0],memory={r.split(':')[0]:r.split(':',1)[1].strip() for r in status if r.split(':')[0] in ('VmRSS','VmSwap','Threads')})
a=state();r=dict(observed_at=datetime.datetime.now().astimezone().isoformat(),container_ID=CID,PID=PID,actual_started_UTC=START,state_before=a,read_only=True,signals_sent=0,source_or_resource_or_task_changes=0)
if a['Running']:
 r['CPU_before']=sample();time.sleep(5)
 try:r['CPU_after']=sample()
 except FileNotFoundError:r['CPU_after']=None
 if r['CPU_after'] is not None:
  assert r['CPU_before']['start_ticks']==r['CPU_after']['start_ticks'];r['sample_wall_seconds']=r['CPU_after']['monotonic']-r['CPU_before']['monotonic'];r['CPU_delta_seconds']=r['CPU_after']['CPU_seconds']-r['CPU_before']['CPU_seconds']
r['state_after']=state();logs=subprocess.run(['docker','logs','--tail','12',CID],capture_output=True,text=True)
r['production_log_tail']=dict(exit_code=logs.returncode,stdout=logs.stdout,stderr=logs.stderr);records=[]
for line in logs.stdout.splitlines():
 try:v=json.loads(line)
 except ValueError:continue
 if isinstance(v,dict):records.append(v)
r['last_actual_callback']=records[-1] if records else None
r['CPU_growth_alone_not_useful_numerical_progress_proof']=True
print(json.dumps(r))
'''
def main():
 o=json.loads((P/'operating-plan-current.json').read_bytes());a=o['current_snapshot']['teacher1337']['current_active_sequence_attempt'];assert a['sequence']=='0048' and a['container_ID']=='2a49135a9a5efcc5076844fb79af48774b80207fb8026561dd38dfa9ffa08403' and a['PID']==422191
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True,timeout=35)
 at=datetime.datetime.now().astimezone();d=P/('current0048-bounded-readonly-'+at.strftime('%Y%m%dT%H%M%S'));d.mkdir();f=d/'observation.json'
 record=dict(at=at.isoformat(),actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,observer_source_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),observation_failure_does_not_imply_terminal=True)
 f.write_text(json.dumps(record,indent=2)+'\n')
 if r.returncode:print(json.dumps(dict(path=str(f),observation_failed=True,terminal_not_inferred=True)));return
 v=json.loads(r.stdout);print(json.dumps(dict(path=str(f),status=v['state_after']['Status'],last_actual_callback=v['last_actual_callback'],CPU_cumulative_seconds=(v.get('CPU_after') or {}).get('CPU_seconds'),CPU_delta_seconds=v.get('CPU_delta_seconds'),sample_wall_seconds=v.get('sample_wall_seconds'))))
if __name__=='__main__':main()
