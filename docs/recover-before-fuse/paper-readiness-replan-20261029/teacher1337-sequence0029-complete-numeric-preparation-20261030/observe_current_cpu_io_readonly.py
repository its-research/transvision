"""One identity-bound5s CPU/IO sample of current0029; never signal or change limits."""
from pathlib import Path
import datetime,json,shlex,subprocess
P=Path(__file__).resolve().parent
REMOTE=r'''
import pathlib,subprocess,json,time,os
item=json.loads(subprocess.check_output(['docker','inspect','rbf-original1337-first0029-cache-numeric-20261030-numeric'],text=True))[0]
assert item['Id']=='99933dbf66e52509c03c05251d4549a8a36bf5a0085bd8b1f5affb4fab7eabbd'
assert item['State']['Running'] and item['State']['Pid']==350615
pid=350615;root=pathlib.Path('/proc')/str(pid);hz=os.sysconf('SC_CLK_TCK')
def threads():
 out={}
 for path in (root/'task').iterdir():
  try:
   raw=(path/'stat').read_text();x=raw[raw.rfind(')')+2:].split();out[path.name]=dict(CPU=(int(x[11])+int(x[12]))/hz,start_ticks=int(x[19]),state=x[0],wchan=(path/'wchan').read_text().strip())
  except FileNotFoundError:pass
 return out
def io():return {k:int(v) for k,v in (line.split(':') for line in (root/'io').read_text().splitlines())}
a=threads();assert a[str(pid)]['start_ticks']==27507393;ia=io();start=time.monotonic();time.sleep(5);b=threads();ib=io();wall=time.monotonic()-start;assert b[str(pid)]['start_ticks']==a[str(pid)]['start_ticks']
print(json.dumps(dict(at=time.time(),PID=pid,container_ID=item['Id'],StartedAt=item['State']['StartedAt'],wall_sample_seconds=wall,threads_before=a,threads_after=b,thread_CPU_delta={k:b[k]['CPU']-v['CPU'] for k,v in a.items() if k in b and b[k]['start_ticks']==v['start_ticks']},io_delta={k:ib[k]-ia[k] for k in ia},signals_sent=0,resource_changes=0,CPU_IO_alone_does_not_prove_numeric_progress=True)))
'''
def main():
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True)
 now=datetime.datetime.now().astimezone();p=P/('readonly-CPU-IO-'+now.strftime('%Y%m%dT%H%M%S')+'.json')
 with p.open('x') as f:json.dump(dict(at=now.isoformat(),actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2);f.write('\n')
 if r.returncode!=0:
  print(json.dumps(dict(saved=str(p),observation_failed=True,task_terminal_not_inferred=True)));return
 x=json.loads(r.stdout);print(json.dumps(dict(saved=str(p),wall_seconds=x['wall_sample_seconds'],thread_CPU_delta=sum(x['thread_CPU_delta'].values()),main_thread_CPU_seconds=x['threads_after']['350615']['CPU'],io_delta=x['io_delta'])))
if __name__=='__main__':main()
