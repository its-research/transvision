
import json,sys,os,hashlib
from pathlib import Path
from shared_input_storage_supervisor_candidate import supervise
r=Path(__file__).resolve().parent
pins=json.loads((r/'source-pins.json').read_bytes())
for n,h in pins.items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h
q=json.loads((r/'qualification-contract.json').read_bytes());c=q['resource_contract'];image=q['image']
slot=Path('/home/lbin/rbf-shared-forest-teacher-storage-slot');slot.mkdir(exist_ok=True)
assert not slot.is_symlink() and slot.resolve()==slot
cmd=['docker','run','--interactive','--pull=never','--name',r.name,'--user',str(os.getuid())+':'+str(os.getgid()),
 '--cpuset-cpus',str(c['CPU_affinity'][0]),'--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
 '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--env','OPENBLAS_NUM_THREADS=1','--env','OMP_NUM_THREADS=1',
 '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(r)+',dst=/job,readonly',
 '--mount','type=bind,src='+str(r/'output')+',dst=/output',
 '--entrypoint','python3',image,'/job/job.py']
policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_name':r.name,'image':image,
 'CPU':c['CPU_affinity'][0],'network':'none','job_root':str(r),'contract_name':'qualification-contract.json',
 'contract_sha256':pins['qualification-contract.json'],'resource_key':'resource_contract','wall_seconds':c['wall_seconds']}
result=supervise(lease_slot=slot,admission_plan=q['shared_admission_plan'],root=r,command=cmd,policy_template=policy,
 request={'manifest_sha256':q['manifest_sha256'],'payload_bytes':q['expected_bytes']+q['manifest_frame_bytes']},guard_path=r/'exact_container_wall_guard.py',
 expected_guard_sha256=pins['exact_container_wall_guard.py'],payload_source_fd=0,payload_bytes=q['expected_bytes']+q['manifest_frame_bytes'])
print(json.dumps(result))
