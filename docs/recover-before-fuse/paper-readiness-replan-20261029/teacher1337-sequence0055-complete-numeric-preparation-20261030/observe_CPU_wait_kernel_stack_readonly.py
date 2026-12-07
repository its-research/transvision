import subprocess,shlex,json,datetime,time
from pathlib import Path
REMOTE=r'''
import subprocess,json,time,os
from pathlib import Path
name='rbf-original1337-first0055-cache-numeric-20261030-numeric'
expected='86fac7d7b83da4b7be077dfb46c56f8c5fbb0bda614029e62a6f7471a9dcd561'
def state():
 d=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0];assert d['Id']==expected
 return d['State']
s=state();assert s['Running'] and s['Pid']==330880;pid=s['Pid'];hz=os.sysconf('SC_CLK_TCK')
def snapshot():
 rows={}
 for p in (Path('/proc')/str(pid)/'task').iterdir():
  try:
   f=(p/'stat').read_text().rsplit(')',1)[1].split();rows[p.name]=dict(state=f[0],CPU_ticks=int(f[11])+int(f[12]),start_ticks=int(f[19]))
  except FileNotFoundError:pass
 return rows
a=snapshot();start=time.monotonic();time.sleep(5);b=snapshot();wall=time.monotonic()-start;assert state()['Pid']==pid
rows=[]
for tid,v in b.items():
 if tid not in a or a[tid]['start_ticks']!=v['start_ticks']:continue
 row=dict(TID=int(tid),state=v['state'],CPU_cumulative_seconds=v['CPU_ticks']/hz,CPU_delta_seconds=(v['CPU_ticks']-a[tid]['CPU_ticks'])/hz)
 base=Path('/proc')/str(pid)/'task'/tid
 for label,filename in [('wait_channel','wchan'),('kernel_stack','stack')]:
  try:row[label]=(base/filename).read_text()[:8192]
  except OSError as exc:row[label]=dict(unavailable=type(exc).__name__)
 rows.append(row)
logs=subprocess.run(['docker','logs','--tail','4',name],capture_output=True,text=True)
print(json.dumps(dict(at=time.time(),container_ID=expected,PID=pid,state=s,sample_wall_seconds=wall,threads=rows,CPU_delta_seconds=sum(x['CPU_delta_seconds'] for x in rows),equivalent_cores=sum(x['CPU_delta_seconds'] for x in rows)/wall,last_logs=logs.stdout.splitlines(),last_stderr=logs.stderr[-4096:],stack_scope='kernel stack only; not Python/native user stack',signals_sent=False,debugger_attached=False,resource_limits_set=False,task_changes=0)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True,timeout=60)
p=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-sequence0055-complete-numeric-preparation-20261030')/('readonly-CPU-and-kernel-stack-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json')
p.write_text(json.dumps(dict(actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
d=json.loads(r.stdout);print(json.dumps(dict(record=str(p),CPU_delta_seconds=d['CPU_delta_seconds'],equivalent_cores=d['equivalent_cores'],threads=len(d['threads']),active_threads=[x for x in d['threads'] if x['CPU_delta_seconds']>0],logs=d['last_logs'],stderr=d['last_stderr'])))
