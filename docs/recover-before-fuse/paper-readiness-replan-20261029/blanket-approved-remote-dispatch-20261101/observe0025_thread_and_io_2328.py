"""Exact live container,5second threadCPU/I/O sample, readable kernel stack only."""
from pathlib import Path
import subprocess,json,shlex
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import json,subprocess,time,os,datetime
CID='fd566213db313da4780a3ae5813778d7a744e55bece66f7b042bfcfa32531119'
def inspect():
 j=json.loads(subprocess.check_output(['docker','inspect',CID],text=True))[0]
 assert j['Id']==CID and j['RestartCount']==0
 assert j['State']['StartedAt']=='2026-11-01T12:56:46.067819051Z'
 return j
j=inspect();result=dict(at=datetime.datetime.now().astimezone().isoformat(),container_id=CID,state=j['State'],new_limits_or_signals=False,debugger_attached=False)
if not j['State']['Running']:
 print(json.dumps(result));raise SystemExit(0)
pid=j['State']['Pid'];ticks=os.sysconf('SC_CLK_TCK')
def snapshot():
 rows={}
 for path in (Path('/proc')/str(pid)/'task').iterdir():
  try:
   fields=(path/'stat').read_text().split(') ',1)[1].split();rows[int(path.name)]=dict(state=fields[0],user_seconds=int(fields[11])/ticks,system_seconds=int(fields[12])/ticks)
  except FileNotFoundError:pass
 io={}
 try:io={s.split(':',1)[0]:int(s.split(':',1)[1]) for s in (Path('/proc')/str(pid)/'io').read_text().splitlines()}
 except PermissionError:io=None
 return dict(monotonic=time.monotonic(),threads=rows,io=io)
a=snapshot();time.sleep(5);b=snapshot();after=inspect();assert after['State']['Running'] and after['State']['Pid']==pid
rows=[]
for tid,v in b['threads'].items():
 if tid not in a['threads']:continue
 old=a['threads'][tid];du=v['user_seconds']-old['user_seconds'];ds=v['system_seconds']-old['system_seconds']
 rows.append(dict(tid=tid,**v,user_increment_seconds=du,system_increment_seconds=ds,CPU_increment_seconds=du+ds))
rows.sort(key=lambda r:r['CPU_increment_seconds'],reverse=True)
stacks=[]
for tid in list(dict.fromkeys([pid]+[r['tid'] for r in rows[:2]])):
 row=dict(tid=tid)
 for name in ['wchan','stack']:
  try:row[name]=(Path('/proc')/str(pid)/'task'/str(tid)/name).read_text()
  except (PermissionError,FileNotFoundError) as e:row[name+'_unavailable']=type(e).__name__
 stacks.append(row)
logs=subprocess.run(['docker','logs','--tail','10',CID],capture_output=True,text=True)
progress=[]
for line in (logs.stdout+'\n'+logs.stderr).splitlines():
 try:v=json.loads(line)
 except ValueError:continue
 if isinstance(v,dict) and ('stage' in v or 'completed_events' in v):progress.append(v)
result.update(observed_until=datetime.datetime.now().astimezone().isoformat(),PID=pid,sample_wall_seconds=b['monotonic']-a['monotonic'],threads=rows,readable_kernel_wait_stacks=stacks,IO_counters=b['io'],IO_increment={k:b['io'][k]-a['io'][k] for k in b['io']} if a['io'] is not None and b['io'] is not None else None,recent_actual_progress=progress,Python_or_native_user_call_stack_obtained=False,effective_computation_not_inferred_from_CPU_alone=True,Mac_computation=False)
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=30)
with (D/'0025-thread-IO-observation-execution-20261101T2328.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
assert r.returncode==0,r.stderr
with (D/'0025-thread-IO-observation-20261101T2328.json').open('x') as f:f.write(r.stdout+'\n')
result=json.loads(r.stdout)
print(json.dumps({k:v for k,v in result.items() if k!='threads'}|dict(top_threads=result.get('threads',[])[:3])))
