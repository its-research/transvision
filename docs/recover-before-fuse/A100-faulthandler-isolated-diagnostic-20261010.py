import os,json,subprocess,sys,platform
os.environ['CUDA_VISIBLE_DEVICES']=''
from clearml import Task
t=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='A100 CPython faulthandler isolated diagnostic',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
child="""import faulthandler,threading,time,types,os
stop=threading.Event()
def template():return 1
def churn():
 while not stop.is_set():
  code=template.__code__.replace();function=types.FunctionType(code,{});function();function=None;code=None
w=threading.Thread(target=churn);w.start()
with open(os.devnull,'w') as f:
 faulthandler.dump_traceback_later(0.001,repeat=True,file=f)
 try:time.sleep(2)
 finally:faulthandler.cancel_dump_traceback_later();stop.set();w.join()
print('completed')
"""
report={'python':sys.version,'platform':platform.platform(),'scientific_replay_executed':False,'trials':[]}
for i in range(5):
 try:
  p=subprocess.run([sys.executable,'-c',child],capture_output=True,text=True,timeout=15)
  report['trials'].append({'trial':i,'returncode':p.returncode,'stdout':p.stdout[-500:],'stderr':p.stderr[-1000:]})
 except subprocess.TimeoutExpired:report['trials'].append({'trial':i,'timeout':True})
print(json.dumps(report),flush=True)
t.close()
