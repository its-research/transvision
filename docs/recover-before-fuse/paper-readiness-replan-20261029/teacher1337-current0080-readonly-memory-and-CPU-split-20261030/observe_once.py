"""Bounded same-container /proc counters and permitted nonblocking stacks only.
No signals, ptrace attachment, privilege request, resource cap, install or task edits.
"""
from pathlib import Path
import datetime,json,shlex,subprocess
P=Path(__file__).resolve().parent
REMOTE=r'''
from pathlib import Path
import datetime,subprocess,json,time,os,shutil
CID='ac39da6cd35858f158341df16995bfd9d9815f576cf3dd7ef34eba82da9295ee'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
PID=379486

def identity():
 r=subprocess.run(['docker','inspect','--format','{{.Id}} {{.Image}} {{json .State}}',CID],capture_output=True,text=True,check=True)
 a,b,c=r.stdout.strip().split(' ',2);assert a==CID and b==IMAGE
 s=json.loads(c);assert not s.get('Running') or s['Pid']==PID
 return s

def safe(path):
 try:return dict(ok=True,text=path.read_text())
 except OSError as e:return dict(ok=False,error=type(e).__name__,errno=e.errno)

def stat(path):
 s=path.read_text();v=s[s.rfind(')')+2:].split();return dict(state=v[0],CPU_ticks=int(v[11])+int(v[12]),user_ticks=int(v[11]),system_ticks=int(v[12]),start_ticks=int(v[19]),minor_faults=int(v[7]),major_faults=int(v[9]))

def memory_status(root):
 r=safe(root/'status')
 if not r['ok']:return r
 keep=('VmRSS','VmSwap','VmSize','VmHWM','RssAnon','RssFile','RssShmem','Threads')
 return dict(ok=True,fields={line.split(':')[0]:line.split(':',1)[1].strip() for line in r['text'].splitlines() if line.split(':')[0] in keep})

def host_memory():
 values={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
 return {key:values[key] for key in ('MemAvailable','MemTotal','SwapFree','SwapTotal')}

def io(root):
 r=safe(root/'io')
 if r['ok']:return dict(ok=True,counters={line.split(':')[0]:int(line.split()[1]) for line in r['text'].splitlines()})
 return r

def threads(root):
 out={}
 for t in (root/'task').iterdir():
  try:out[t.name]=dict(stat=stat(t/'stat'),wchan=safe(t/'wchan'),syscall=safe(t/'syscall'),kernel_stack=safe(t/'stack'))
  except FileNotFoundError:pass
 return out

result=dict(at=datetime.datetime.now().astimezone().isoformat(),container_ID=CID,read_only=True,signals_sent=0,ptrace_attach_calls=0,task_or_source_or_resources_modified=False)
result['state_before']=identity();root=Path('/proc')/str(PID)
if result['state_before']['Running']:
 a=stat(root/'stat');assert a['start_ticks']==29903772
 result['memory_before']=memory_status(root);result['host_memory_before']=host_memory()
 ia=io(root);ta=threads(root);began=time.monotonic();time.sleep(5);tb=threads(root);ib=io(root);b=stat(root/'stat');wall=time.monotonic()-began
 assert a['start_ticks']==b['start_ticks'];hz=os.sysconf('SC_CLK_TCK')
 result['memory_after']=memory_status(root);result['host_memory_after']=host_memory()
 result['CPU_user_delta_seconds']=(b['user_ticks']-a['user_ticks'])/hz;result['CPU_system_delta_seconds']=(b['system_ticks']-a['system_ticks'])/hz
 result['memory_pressure']=safe(Path('/proc/pressure/memory'));result['io_pressure']=safe(Path('/proc/pressure/io'))
 result['own_cgroup_membership']=safe(root/'cgroup')
 result.update(PID=PID,wall_seconds=wall,CPU_cumulative_seconds=b['CPU_ticks']/hz,CPU_delta_seconds=(b['CPU_ticks']-a['CPU_ticks'])/hz,major_fault_delta=b['major_faults']-a['major_faults'],minor_fault_delta=b['minor_faults']-a['minor_faults'],io_before=ia,io_after=ib)
 if ia['ok'] and ib['ok']:result['io_delta']={k:ib['counters'][k]-v for k,v in ia['counters'].items() if k in ib['counters']}
 result['stable_threads']={k:dict(CPU_delta_seconds=(tb[k]['stat']['CPU_ticks']-v['stat']['CPU_ticks'])/hz,before=v,after=tb[k]) for k,v in ta.items() if k in tb and v['stat']['start_ticks']==tb[k]['stat']['start_ticks']}
 yama=safe(Path('/proc/sys/kernel/yama/ptrace_scope'));pyspy=shutil.which('py-spy');result['passive_stack_tool_availability']=dict(ptrace_scope=yama,py_spy_path=pyspy,new_tool_installed=False)
 # Only a documented nonblocking dump with globally permitted memory reads is eligible.
 result['python_stack']=dict(obtained=False,reason='No eligible signal-free nonblocking reader observed; no sudo/attach/install attempted')
 if pyspy and yama.get('text','').strip()=='0':
  helptext=subprocess.run([pyspy,'dump','--help'],capture_output=True,text=True,timeout=10)
  if helptext.returncode==0 and '--nonblocking' in helptext.stdout:
   trace=subprocess.run([pyspy,'dump','--nonblocking','--pid',str(PID)],capture_output=True,text=True,timeout=15)
   result['python_stack']=dict(obtained=trace.returncode==0,returncode=trace.returncode,stdout=trace.stdout,stderr=trace.stderr,nonblocking=True,no_retry=True)
result['state_after']=identity()
logs=subprocess.run(['docker','logs','--tail','8',CID],capture_output=True,text=True);result['production_log_tail']=dict(exit_code=logs.returncode,stdout=logs.stdout,stderr=logs.stderr)
result['CPU_IO_or_kernel_state_alone_not_useful_numerical_progress_proof']=True
print(json.dumps(result))
'''

def main():
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True,timeout=55)
 now=datetime.datetime.now().astimezone();out=P/('read-only-observation-'+now.strftime('%Y%m%dT%H%M%S')+'.json')
 with out.open('x') as f:json.dump(dict(at=now.isoformat(),actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2);f.write('\n')
 if r.returncode:print(json.dumps(dict(saved=str(out),observation_failed=True,terminal_not_inferred=True)));return
 x=json.loads(r.stdout);print(json.dumps(dict(saved=str(out),status=x['state_after']['Status'],CPU_delta_seconds=x.get('CPU_delta_seconds'),sample_wall_seconds=x.get('wall_seconds'),CPU_user_delta=x.get('CPU_user_delta_seconds'),CPU_system_delta=x.get('CPU_system_delta_seconds'),memory=x.get('memory_after'),host_memory=x.get('host_memory_after'),major_fault_delta=x.get('major_fault_delta'),io_delta=x.get('io_delta'),python_stack=x.get('python_stack'),passive_tools=x.get('passive_stack_tool_availability'))))
if __name__=='__main__':main()
