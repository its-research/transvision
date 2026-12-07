"""One5s identity-bound sample of existing0080 plus actual production log tail."""
from pathlib import Path
import datetime,json,shlex,subprocess
P=Path(__file__).resolve().parent
REMOTE=r'''
from pathlib import Path
import subprocess,json,time,os
cid='ac39da6cd35858f158341df16995bfd9d9815f576cf3dd7ef34eba82da9295ee'
def inspect():
 x=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0];assert x['Id']==cid and x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';return x
x=inspect();result=dict(at=time.time(),container_ID=cid,state_before=x['State'],read_only=True,signals_sent=0,resource_changes=0,CPU_alone_does_not_prove_numerical_progress=True)
if x['State']['Running']:
 pid=x['State']['Pid'];assert pid==379486;root=Path('/proc')/str(pid);hz=os.sysconf('SC_CLK_TCK')
 def stat(path):
  raw=path.read_text();v=raw[raw.rfind(')')+2:].split();return dict(start_ticks=int(v[19]),CPU_seconds=(int(v[11])+int(v[12]))/hz,state=v[0])
 def threads():
  out={}
  for p in (root/'task').iterdir():
   try:out[p.name]=stat(p/'stat')
   except FileNotFoundError:pass
  return out
 try:
  proc_a=stat(root/'stat');a=threads();start=time.monotonic();time.sleep(5);b=threads();proc_b=stat(root/'stat');wall=time.monotonic()-start;assert proc_a['start_ticks']==proc_b['start_ticks']
  delta={k:b[k]['CPU_seconds']-v['CPU_seconds'] for k,v in a.items() if k in b and b[k]['start_ticks']==v['start_ticks']}
  result.update(PID=pid,process_start_ticks=proc_b['start_ticks'],sample_wall_seconds=wall,process_CPU_cumulative_seconds=proc_b['CPU_seconds'],process_CPU_delta_seconds=proc_b['CPU_seconds']-proc_a['CPU_seconds'],stable_thread_CPU_delta_seconds=delta,new_or_exited_threads_not_in_stable_delta=True)
 except FileNotFoundError:result['sampling_process_disappeared_terminal_not_inferred']=True
result['state_after']=inspect()['State'];log=subprocess.run(['docker','logs','--tail','25',cid],capture_output=True,text=True);result.update(at=time.time(),stdout_tail=log.stdout,stderr_tail=log.stderr,log_read_exit=log.returncode)
records=[]
for line in log.stdout.splitlines():
 try:r=json.loads(line)
 except json.JSONDecodeError:continue
 if isinstance(r,dict) and any(k in r for k in ['stage','component','completed_events']):records.append(r)
result['latest_actual_progress_records']=records
print(json.dumps(result))
'''
def main():
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True,timeout=40)
 now=datetime.datetime.now().astimezone();out=P/('readonly-CPU-production-'+now.strftime('%Y%m%dT%H%M%S')+'.json')
 with out.open('x') as f:json.dump(dict(at=now.isoformat(),actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2);f.write('\n')
 if r.returncode:print(json.dumps(dict(saved=str(out),observation_failed=True,terminal_not_inferred=True)));return
 x=json.loads(r.stdout);print(json.dumps(dict(saved=str(out),status=x['state_after']['Status'],CPU_delta_seconds=x.get('process_CPU_delta_seconds'),sample_wall_seconds=x.get('sample_wall_seconds'),actual_latest_progress=x['latest_actual_progress_records'][-1:])))
if __name__=='__main__':main()
