
import json,sys,os,hashlib
from pathlib import Path
from shared_storage_supervisor_candidate import supervise
r=Path(__file__).resolve().parent;p=json.load(sys.stdin)
pins=json.loads((r/'source-pins.json').read_bytes())
for n,h in pins.items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h
q=json.loads((r/'qualification-contract.json').read_bytes());c=q['resource_contract'];image=q['image']
slot=Path('/home/lbin/rbf-shared-forest-teacher-storage-slot');slot.mkdir(exist_ok=True)
assert not slot.is_symlink() and slot.resolve()==slot
cmd=['docker','run','--interactive','--pull=never','--name',r.name,'--user',str(os.getuid())+':'+str(os.getgid()),
 '--cpuset-cpus',str(c['CPU_affinity'][0]),'--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
 '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--env','TMPDIR=/output','--env','OPENBLAS_NUM_THREADS=1','--env','OMP_NUM_THREADS=1',
 '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(r)+',dst=/job,readonly',
 '--mount','type=bind,src='+str(r/'output')+',dst=/output',
 '--mount','type=bind,src=/home/lbin/rbf-recovery2027-threaded-runtime-20261019/runtime,dst=/runtime,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-recovery2027-raw-binding-20261019/output,dst=/raw,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-recovery2027-context-binding-20261019/output,dst=/context,readonly',
 '--entrypoint','python3',image,'/job/job.py']
policy={'kind':'rbf_conditional_ETA_wall_guard_candidate_v1','container_name':r.name,'image':image,
 'CPU':c['CPU_affinity'][0],'network':'none','job_root':str(r),'contract_name':'qualification-contract.json',
 'contract_sha256':pins['qualification-contract.json'],'resource_key':'resource_contract','wall_seconds':c['wall_seconds'],'eta_extension':q['eta_extension']}
result=supervise(lease_slot=slot,admission_plan=q['shared_admission'],root=r,command=cmd,policy_template=policy,
 request=dict(p,source_pins=pins),guard_path=r/'conditional_container_wall_guard_candidate.py',
 expected_guard_sha256=pins['conditional_container_wall_guard_candidate.py'])
print(json.dumps(result))
