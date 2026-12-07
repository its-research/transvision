import os,threading
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['NVIDIA_VISIBLE_DEVICES']='void'
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
done=threading.Event()
def watchdog():
 if not done.wait(120):os._exit(124)
threading.Thread(target=watchdog,daemon=True).start()
from clearml import Task
task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='rank2 CPU readonly user-authorized 20261021',auto_connect_frameworks=False,auto_connect_arg_parser=False,auto_resource_monitoring=False)
"""Read-only /proc sampler. Never signals, attaches to or writes target processes."""
import json,os,time
from pathlib import Path
TARGET='36eaa02cf66240819b4d9c85a605be73'
HOST='74b96c818a81'
def read(p,n=65536):
 with open(p,'rb') as f:
  b=f.read(n+1)
 if len(b)>n: raise ValueError('read limit')
 return b
assert read('/proc/1/root/etc/hostname').decode().strip()==HOST
hz=os.sysconf('SC_CLK_TCK')
def sample():
 out=[]
 for p in sorted(Path('/proc').glob('[0-9]*'),key=lambda p:int(p.name))[:4096]:
  try:
   env=dict(x.split(b'=',1) for x in read(p/'environ').split(b'\0') if b'=' in x)
   if not any(env.get(k)==TARGET.encode() for k in (b'CLEARML_TASK_ID',b'TRAINS_TASK_ID')):continue
   if int(p.name)==os.getpid():continue
   # Export only matching rank-scratch database identities, never arbitrary paths.
   identities=[]
   for fd in list((p/'fd').iterdir())[:4096]:
    try:
     link=os.readlink(fd)
     if 'semantic-rank2-scratch' in link:identities.append(link.rsplit('semantic-rank2-scratch',1)[-1][-200:])
    except OSError:pass
   ts=[]
   for t in list((p/'task').iterdir())[:256]:
    try:
     a=read(t/'stat',8192).decode().rsplit(') ',1)[1].split()
     r={'tid':int(t.name),'state':a[0],'utime':int(a[11]),'stime':int(a[12]),'start':int(a[19])}
     for key in ('wchan','stack'):
      try:r[key]=read(t/key,8192).decode()
      except OSError:r[key]='unavailable'
     ts.append(r)
    except OSError:pass
   out.append({'pid':int(p.name),'rank2_database_fds':identities,'threads':ts})
  except (OSError,ValueError):pass
 return {'monotonic':time.monotonic(),'unix':time.time(),'processes':out}
a=sample();time.sleep(10);b=sample()
result={'target':TARGET,'hostname':HOST,'clock_ticks':hz,'samples':[a,b],
 'target_signalled':False,'ptrace_used':False,'python_stack_available':False}
print('RANK2_PROBE_RESULT '+json.dumps(result),flush=True)
task.upload_artifact('rank2-readonly-samples',result,wait_on_upload=True)
task.close()
done.set()
