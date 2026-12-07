"""Two synthetic conditional-wall lifecycle cases; no real input or retry."""
from pathlib import Path
import base64, hashlib, json, shlex, subprocess
import qualify_guard_first_supervisor_linux_ssh112 as baseline
HERE=Path(__file__).resolve().parent
REMOTE='/home/lbin/rbf-conditional-eta-lifecycle-controls-v2-20261019'
HARNESS=r'''
from pathlib import Path
import os,json,hashlib
from conditional_container_supervisor_candidate import supervise
r=Path(__file__).resolve().parent
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
job="""import sys,json,time,os,signal
sys.path.insert(0,'/candidate')
from durable_eta_log_candidate import DurableETALog
from storage_stage_eta_candidate import StageETA
p=json.load(sys.stdin)
assert os.sched_getaffinity(0)=={2}
assert os.environ['CUDA_VISIBLE_DEVICES']==''
signal.signal(signal.SIGTERM,signal.SIG_IGN)
writer=DurableETALog('/output/eta.jsonl',attempt_id=p['attempt'],max_bytes=1048576)
stage=StageETA('synthetic_work',total=None if p['unknown'] else 100,unit='steps')
writer.emit(stage.report())
for i in range(1,9):
 time.sleep(1)
 if p['progress']:writer.emit(stage.report(i))
writer.close()
from pathlib import Path
Path('/output/done.json').write_text(json.dumps({'synthetic':True}))
"""
results=[]
for name,progress in [('supported-extension',True),('fresh-unknown-extension',True),('stale-no-extension',False)]:
 root=r/name;root.mkdir();(root/'output').mkdir();(root/'job.py').write_text(job)
 attempt=r.name+'-'+name
 extension={'authority':'112可以超过四小时，只要eta日志齐全','attempt_id':attempt,
   'poll_seconds':1,'max_log_bytes':1048576,'max_log_age_seconds':4,'allow_unknown_eta':True}
 resources={'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0,'wall_seconds':4}
 raw=json.dumps({'resource_contract':resources,'eta_extension':extension}).encode()
 (root/'contract.json').write_bytes(raw)
 policy={'kind':'rbf_conditional_ETA_wall_guard_candidate_v1','container_name':attempt,
   'image':image,'CPU':2,'network':'none','job_root':str(root),'contract_name':'contract.json',
   'contract_sha256':hashlib.sha256(raw).hexdigest(),'resource_key':'resource_contract',
   'wall_seconds':4,'eta_extension':extension}
 cmd=['docker','run','--interactive','--pull=never','--name',attempt,
   '--user',str(os.getuid())+':'+str(os.getgid()),'--cpuset-cpus','2','--cpus','1',
   '--memory','2g','--memory-swap','2g','--pids-limit','64','--network','none','--read-only',
   '--cap-drop','ALL','--security-opt','no-new-privileges','--env','CUDA_VISIBLE_DEVICES=',
   '--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
   '--mount','type=bind,src='+str(root)+',dst=/job,readonly',
   '--mount','type=bind,src='+str(root/'output')+',dst=/output',
   '--mount','type=bind,src='+str(r)+',dst=/candidate,readonly',
   '--entrypoint','python3',image,'/job/job.py']
 result=supervise(root=root,command=cmd,policy_template=policy,
   request={'attempt':attempt,'progress':progress,'unknown':name=='fresh-unknown-extension'},guard_path=r/'conditional_container_wall_guard_candidate.py',
   expected_guard_sha256=hashlib.sha256((r/'conditional_container_wall_guard_candidate.py').read_bytes()).hexdigest())
 state=result['final_state'];assert not state['Running'] and not state['OOMKilled']
 from datetime import datetime
 duration=(datetime.fromisoformat(state['FinishedAt'].replace('Z','+00:00'))-
           datetime.fromisoformat(state['StartedAt'].replace('Z','+00:00'))).total_seconds()
 admission=json.loads((root/'supervision/input-admission.json').read_bytes())
 assert admission['guard_ready_before_request']
 if progress:
  assert state['ExitCode']==0 and (root/'output/done.json').exists() and duration>4
 else:
  assert state['ExitCode']==137 and not (root/'output/done.json').exists()
 observations=[json.loads(x.read_bytes()) for x in sorted((root/'supervision/guard/eta-observations').glob('*.json'))]
 assert observations
 results.append({'case':name,'result':result,'duration_seconds':duration,
   'guard_ready_before_request':True,'observations':observations,'scientific_acceptance':False})
value={'status':'completed','cases':results,'real_inputs_mounted':False,'scientific_acceptance':False}
(r/'result.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
'''
if __name__=='__main__':
    out=HERE/'conditional-eta-lifecycle-launch-v2-20261019.json'
    assert not out.exists()
    names=('conditional_container_supervisor_candidate.py','conditional_container_wall_guard_candidate.py',
           'eta_guard_observation_candidate.py','durable_eta_log_candidate.py',
           'conditional_eta_extension_candidate.py','storage_stage_eta_candidate.py')
    files={n:(HERE/n).read_bytes() for n in names};files['harness.py']=HARNESS.encode()
    compile(HARNESS,'harness','exec')
    value={'root':REMOTE,'files':{n:{'data':base64.b64encode(b).decode(),'sha256':hashlib.sha256(b).hexdigest()} for n,b in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112',
       'python3 -u -c '+shlex.quote(baseline.DEPLOY)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
       'source_pins':{n:hashlib.sha256(b).hexdigest() for n,b in files.items()},'real_inputs_mounted':False,'scientific_acceptance':False}
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record));raise SystemExit(run.returncode)
