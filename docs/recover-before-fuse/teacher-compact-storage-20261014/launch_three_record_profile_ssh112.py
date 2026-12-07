"""Bounded read-only cost diagnosis; never replays the failed full sequence."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import qualify_guard_first_supervisor_linux_ssh112 as lifecycle

HERE=Path(__file__).resolve().parent

HARNESS=r'''
from pathlib import Path
import os,json,subprocess,hashlib
from guard_first_container_supervisor_candidate import supervise
r=Path(__file__).resolve().parent;(r/'output').mkdir()
old=Path('/home/lbin/rbf-teacher-sequence0010-cached-numeric-20261015')
assert not Path('/proc/960886').exists()
assert json.loads((old/'supervisor-terminal.json').read_bytes())['returncode']==137
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
resources={'CPU_affinity':[1],'RAM_bytes':2*1024**3,'swap_bytes':0,'wall_seconds':60}
raw=json.dumps({'resource_contract':resources,'scope':'3read-only records, not full failed experiment retry'},indent=2).encode()
(r/'contract.json').write_bytes(raw)
policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_name':r.name,'image':image,
 'CPU':1,'network':'none','job_root':str(r),'contract_name':'contract.json',
 'contract_sha256':hashlib.sha256(raw).hexdigest(),'resource_key':'resource_contract','wall_seconds':60}
cmd=['docker','run','--interactive','--pull=never','--name',r.name,'--user',str(os.getuid())+':'+str(os.getgid()),
 '--cpuset-cpus','1','--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
 '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void',
 '--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(r)+',dst=/job,readonly',
 '--mount','type=bind,src='+str(r/'output')+',dst=/output',
 '--mount','type=bind,src='+str(old/'runtime')+',dst=/runtime,readonly',
 '--mount','type=bind,src='+str(old/'namespace')+',dst=/Volumes/Data/test/recover-before-fuse,readonly',
 '--mount','type=bind,src='+str(old/'output/verification')+',dst=/retained,readonly',
 '--entrypoint','python3',image,'/job/job.py']
result=supervise(root=r,command=cmd,policy_template=policy,
 request={'source_pins':json.loads((r/'source-pins.json').read_bytes())},
 guard_path=r/'exact_container_wall_guard.py',expected_guard_sha256=hashlib.sha256((r/'exact_container_wall_guard.py').read_bytes()).hexdigest())
assert result['final_state']['ExitCode']==0
print(json.dumps({'status':'completed','profile_sha256':hashlib.sha256((r/'output/profile.json').read_bytes()).hexdigest(),'scientific_acceptance':False}))
'''


if __name__=='__main__':
    out=HERE/'three-record-profile-launch-20261015.json'
    assert not out.exists()
    files={'job.py':(HERE/'profile_three_retained_teacher_records.py').read_bytes(),
        'harness.py':HARNESS.encode(),'numeric-contract.json':(HERE/'sequence0010-cached-numeric-candidate-contract-20261015.json').read_bytes(),
        'oracle-sources.json':(HERE/'original-oracle-container-probe-files.json').read_bytes()}
    for name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
        files[name]=(HERE/name).read_bytes()
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()}
    files['source-pins.json']=json.dumps(pins).encode()
    compile(HARNESS,'three_record_profile_harness','exec')
    deploy=lifecycle.DEPLOY.replace('assert 2 not in occupied','assert 1 not in occupied').replace('CPU2 task','CPU1 task')
    value={'root':'/home/lbin/rbf-three-record-frozen-numeric-profile-20261015',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'profile_scope':'3records, CPU1/1CPU/2GiB/zeroSwap/60s/CUDAoff/networknone',
        'failed_full_sequence_retried':False,'scientific_acceptance':False}
    with out.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
