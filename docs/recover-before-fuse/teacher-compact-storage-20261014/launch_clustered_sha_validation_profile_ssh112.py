"""Synthetic full-SQLite transport profile; guard ready before job input."""
import base64
import hashlib
import json
import shlex
import subprocess

import launch_real_virtual_storage_ssh112 as original
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle

HERE=original.HERE
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-clustered-sha-validation-profile-20261016'

HARNESS=r'''
from pathlib import Path
import os,json,hashlib
from guard_first_container_supervisor_candidate import supervise
r=Path(__file__).resolve().parent;out=r/'output';out.mkdir()
pins=json.loads((r/'source-pins.json').read_bytes())
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
raw=(r/'qualification-contract.json').read_bytes()
policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_name':r.name,
 'image':image,'CPU':2,'network':'none','job_root':str(r),'contract_name':'qualification-contract.json',
 'contract_sha256':hashlib.sha256(raw).hexdigest(),'resource_key':'resource_contract','wall_seconds':240}
cmd=['docker','run','--interactive','--pull=never','--name',r.name,'--user',str(os.getuid())+':'+str(os.getgid()),
 '--cpuset-cpus','2','--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
 '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(r)+',dst=/job,readonly',
 '--mount','type=bind,src='+str(out)+',dst=/output',
 '--mount','type=bind,src=/home/lbin/rbf-virtual-storage-pipeline-controls-20261015,dst=/code,readonly',
 '--entrypoint','python3',image,'/job/job.py']
result=supervise(root=r,command=cmd,policy_template=policy,request={'source_pins':pins},
 guard_path=r/'exact_container_wall_guard.py',expected_guard_sha256=pins['exact_container_wall_guard.py'])
print(json.dumps(result))
'''


if __name__=='__main__':
    destination=HERE/'clustered-sha-validation-profile-launch-20261016.json'
    assert not destination.exists()
    prefix=original.JOB[:original.JOB.index('binding_raw=')]
    prefix=prefix.replace('os.sched_getaffinity(0)=={0}','os.sched_getaffinity(0)=={2}')
    prefix=prefix.replace('(8*1024**3,8*1024**3)','(192*1024**2,192*1024**2)')
    prefix=prefix.replace('signal.alarm(14400)','signal.alarm(240)')
    prefix=prefix.replace('from run_virtual_teacher_storage_qualification import qualify','')
    job=prefix+'''
sys.path.insert(0,str(root))
from profile_clustered_sha_validation_candidate import profile
try:
 result=profile()
 result.update(status='completed',CPU_affinity=[2],RAM_bytes=2*1024**3,swap_bytes=0,
  CUDA_disabled=True,network_disabled=True,memory_peak_bytes=int((cg/'memory.peak').read_text()),source_pins=p['source_pins'])
 raw=json.dumps(result,indent=2,allow_nan=False).encode();assert len(raw)<=1024**2
 (out/'profile.json').write_bytes(raw)
except BaseException as exc:
 (out/'terminal.json').write_text(json.dumps({'status':'failed','error_type':type(exc).__name__,'error':str(exc),'scientific_acceptance':False}))
 raise
else:
 (out/'terminal.json').write_text(json.dumps({'status':'completed','profile_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
'''
    compile(job,'phase_window_SQLite_profile','exec')
    files={'job.py':job.encode(),'harness.py':HARNESS.encode()}
    for name in ('profile_clustered_sha_validation_candidate.py','profile_clustered_sha_manytable_candidate.py','profile_clustered_sha_delay_candidate.py','sequential_sha_pages_candidate.py','window_admission_page_cache_candidate.py','selective_sqlite_page_cache_candidate.py','unbuffered_indexed_archive_candidate.py',
                 'indexed_archive_from_binding_candidate.py','guard_first_container_supervisor_candidate.py',
                 'exact_container_wall_guard.py'):
        files[name]=(HERE/name).read_bytes()
    contract={'software_result_sha256':json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())['software_result_sha256'],
        'resource_contract':{'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0,'wall_seconds':240},
        'synthetic_file_cap_bytes':192*1024**2,'scope':'synthetic240-table SQLite only; no original experiment input mount or failed-member retry'}
    files['qualification-contract.json']=json.dumps(contract,indent=2).encode()
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()}
    files['source-pins.json']=json.dumps(pins).encode()
    value={'root':REMOTE,'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -u -c '+shlex.quote(lifecycle.DEPLOY)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,
        'real_inputs_mounted':False,'original_member_retried':False,'scientific_acceptance':False}
    with destination.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record));raise SystemExit(run.returncode)
