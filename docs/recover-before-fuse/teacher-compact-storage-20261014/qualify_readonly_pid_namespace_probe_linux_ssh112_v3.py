"""Two synthetic containers only; no actual A100/experiment namespace access."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle

HERE=Path(__file__).resolve().parent

TARGET="""import json,sys,time
json.load(sys.stdin)
print(json.dumps({'synthetic_target_ready':True}),flush=True)
time.sleep(20)
"""

OBSERVER="""import json,sys,hashlib
from pathlib import Path
p=json.load(sys.stdin);root=Path('/job')
for name,pin in p['source_pins'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==pin
from check_readonly_pid_namespace_probe_candidate import run_controls
from bounded_pid_namespace_probe_runner_candidate import run,DiagnosticChildFailure
controls=run_controls();source=(root/'readonly_pid_namespace_probe_candidate.py').read_text()
result=run(p['request'],source)
assert result['namespace_hostname_equal'] is True
assert all(any(row['PID']==1 for row in sample['processes']) for sample in result['samples'])
for field,value,reason in [('target_container_hostname','b'*12,'target_namespace_hostname_refused'),('target_task_id','2'*32,'target_task_identity_unproven')]:
 bad=dict(p['request']);bad[field]=value
 try:run(bad,source)
 except DiagnosticChildFailure as error:assert error.safe_reason==reason
 else:raise AssertionError('unproved namespace/task admitted')
out={'status':'completed','controls':controls,'negative_namespace_controls':2,'actual_synthetic_observation':result,
 'real_target_or_experiment_accessed':False,'scientific_acceptance':False,
 'memory_peak_bytes':int(Path('/sys/fs/cgroup/memory.peak').read_text())}
Path('/output/result.json').write_text(json.dumps(out,indent=2))
"""

HARNESS=r'''
from pathlib import Path
import os,json,hashlib,subprocess,threading,time
from guard_first_container_supervisor_candidate import supervise
r=Path(__file__).resolve().parent;pins=json.loads((r/'source-pins.json').read_bytes())
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
target=r/'target';observer=r/'observer'
for folder in (target,observer):
 folder.mkdir();(folder/'output').mkdir()
 for name in list(pins)+['source-pins.json']:os.link(r/name,folder/name)
def prepare(folder,cpu,ram,program,extra):
 resource={'CPU_affinity':[cpu],'RAM_bytes':ram,'swap_bytes':0,'wall_seconds':60}
 raw=json.dumps({'resource_contract':resource,'synthetic_only':True}).encode();(folder/'contract.json').write_bytes(raw)
 policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_name':r.name+'-'+folder.name,
  'image':image,'CPU':cpu,'network':'none','job_root':str(folder),'contract_name':'contract.json',
  'contract_sha256':hashlib.sha256(raw).hexdigest(),'resource_key':'resource_contract','wall_seconds':60}
 cmd=['docker','run','--interactive','--pull=never','--name',policy['container_name'],
  '--user','0:0','--cpuset-cpus',str(cpu),'--cpus','1',
  '--memory',str(ram),'--memory-swap',str(ram),'--pids-limit','64','--network','none','--read-only',
  '--security-opt','no-new-privileges','--env','CUDA_VISIBLE_DEVICES=',
  '--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
  '--env','TMPDIR=/output','--mount','type=bind,src='+str(folder)+',dst=/job,readonly',
  '--mount','type=bind,src='+str(folder/'output')+',dst=/output',*extra,
  '--entrypoint','python3',image,'/job/'+program]
 return cmd,policy
cmd,policy=prepare(target,0,2*1024**3,'target.py',['--hostname','a'*12,'--env','CLEARML_TASK_ID='+'1'*32])
state={}
def target_run():
 try:state['target']=supervise(root=target,command=cmd,policy_template=policy,request={},
  guard_path=target/'exact_container_wall_guard.py',expected_guard_sha256=pins['exact_container_wall_guard.py'])
 except BaseException as error:
  state['target_error']=type(error).__name__
  (r/'synthetic-target-error.json').write_text(json.dumps({'error_type':type(error).__name__,'error':str(error)}))
thread=threading.Thread(target=target_run);thread.start()
ready=target/'supervision/input-admission.json';deadline=time.monotonic()+30
while not ready.exists():
 assert time.monotonic()<deadline and thread.is_alive(),'synthetic target admission failed'
 time.sleep(.05)
cid=json.loads(ready.read_bytes())['container_id']
before=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert before['State']['Running']
cmd,policy=prepare(observer,1,2*1024**3,'observer.py',['--pid','container:'+cid])
result=supervise(root=observer,command=cmd,policy_template=policy,
 request={'source_pins':pins,'request':{'target_task_id':'1'*32,'target_container_hostname':'a'*12}},
 guard_path=observer/'exact_container_wall_guard.py',expected_guard_sha256=pins['exact_container_wall_guard.py'])
assert result['final_state']['ExitCode']==0
after=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert after['State']['Running'] and after['Id']==cid
observer_cid=result['container_id'];info=json.loads(subprocess.check_output(['docker','inspect',observer_cid],text=True))[0]
assert info['HostConfig']['PidMode']=='container:'+cid and not info['HostConfig']['Privileged']
assert not info['HostConfig']['CapAdd'] and not info['HostConfig']['CapDrop']
assert info['Config']['User']=='0:0' and before['Config']['User']=='0:0'
thread.join(65);assert not thread.is_alive() and 'target_error' not in state
assert state['target']['final_state']['ExitCode']==0
summary={'status':'passed','synthetic_target_alive_after_readonly_probe':True,'synthetic_target_natural_exit':True,
 'PID_mode':'one synthetic container only','privileged':False,'host_PID_namespace':False,
 'real_experiments_or_A100_accessed':False,'root_UID_default_Docker_capabilities':True,'extra_capabilities_added':False,'source_pins':pins,'scientific_acceptance':False}
(r/'result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
'''


if __name__=='__main__':
    receipt=HERE/'readonly-PID-namespace-controls-launch-v3-20261015.json';assert not receipt.exists()
    files={'target.py':TARGET.encode(),'observer.py':OBSERVER.encode(),'harness.py':HARNESS.encode()}
    for name in ('readonly_pid_namespace_probe_candidate.py','bounded_pid_namespace_probe_runner_candidate.py',
                 'check_readonly_pid_namespace_probe_candidate.py','guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
        files[name]=(HERE/name).read_bytes()
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()};files['source-pins.json']=json.dumps(pins).encode()
    deploy=lifecycle.DEPLOY.replace('assert 2 not in occupied','assert not ({0,1}&occupied)').replace('CPU2 task','CPU0/1 task')
    value={'root':'/home/lbin/rbf-readonly-PID-namespace-controls-v3-20261015',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,
        'real_experiments_accessed':False,'scientific_acceptance':False}
    receipt.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record));raise SystemExit(run.returncode)
