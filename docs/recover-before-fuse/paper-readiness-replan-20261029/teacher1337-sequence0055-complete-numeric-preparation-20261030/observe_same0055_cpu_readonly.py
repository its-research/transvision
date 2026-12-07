from pathlib import Path
import subprocess,json,datetime,shlex
root=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-sequence0055-complete-numeric-preparation-20261030')
code=r'''
import json,subprocess,time,os,pathlib
name='rbf-original1337-first0055-cache-numeric-20261030-numeric'
def state():
 d=json.loads(subprocess.check_output(['docker','inspect',name]))[0];return dict(Id=d['Id'],State=d['State'])
a=state();assert a['Id']=='86fac7d7b83da4b7be077dfb46c56f8c5fbb0bda614029e62a6f7471a9dcd561'
if not a['State']['Running']:
 print(json.dumps(dict(at=time.time(),container=a,terminal=True,no_retry=True)));raise SystemExit
pid=a['State']['Pid'];hz=os.sysconf('SC_CLK_TCK')
def snap():
 threads={}
 for p in pathlib.Path('/proc',str(pid),'task').iterdir():
  try:
   s=(p/'stat').read_text().rsplit(')',1)[1].split();threads[p.name]=dict(state=s[0],ticks=int(s[11])+int(s[12]),start_ticks=int(s[19]))
  except FileNotFoundError:pass
 io={k:int(v) for k,v in (x.split(':') for x in pathlib.Path('/proc',str(pid),'io').read_text().splitlines())}
 return dict(at=time.time(),threads=threads,io=io)
x=snap();time.sleep(5);y=snap();b=state();assert a['Id']==b['Id'] and b['State']['Pid']==pid and b['State']['Running']
threads=[]
for tid,z in y['threads'].items():
 if tid in x['threads']:
  assert z['start_ticks']==x['threads'][tid]['start_ticks'];threads.append(dict(TID=tid,state=z['state'],CPU_delta_seconds=(z['ticks']-x['threads'][tid]['ticks'])/hz))
logs=subprocess.run(['docker','logs','--tail','8',name],capture_output=True,text=True)
print(json.dumps(dict(at=time.time(),container_before=a,container_after=b,PID=pid,same_live_handle=True,wall_seconds=y['at']-x['at'],CPU_delta_seconds=sum(t['CPU_delta_seconds'] for t in threads),CPU_cumulative_seconds=sum(t['ticks'] for t in y['threads'].values())/hz,threads=threads,io_delta={k:y['io'][k]-v for k,v in x['io'].items()},latest_actual_logs=logs.stdout.splitlines(),stderr=logs.stderr,no_signal_stop_restart_or_limit_change=True,CPU_IO_alone_is_not_numerical_progress=True)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=40)
now=datetime.datetime.now().astimezone();out=root/('readonly-thread-CPU-delta-'+now.strftime('%Y%m%dT%H%M%S')+'.json');out.write_text(json.dumps(dict(at=now.isoformat(),actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,observer_only=True),indent=2)+'\n');print(out);assert r.returncode==0,r.stderr
print(r.stdout)
