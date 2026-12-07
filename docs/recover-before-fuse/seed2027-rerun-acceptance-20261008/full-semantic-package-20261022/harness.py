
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
 '--network','host','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(r)+',dst=/job,readonly',
 '--mount','type=bind,src='+str(r/'output')+',dst=/output',
 '--mount','type=bind,src='+str(r/'namespace')+',dst=/Volumes/Data/test/recover-before-fuse,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/receipts,dst=/Volumes/Data/test/recover-before-fuse/receipts,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/artifacts/rbf-joint-identity-all-row-GPU-admission-v1-20261001,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-joint-identity-all-row-GPU-admission-v1-20261001,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/artifacts/rbf-joint-identity-full-independent-numpy-v1-20261001,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-joint-identity-full-independent-numpy-v1-20261001,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/artifacts/rbf-original-cache-full-numeric-causal-input-audit-v1-20261001,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-full-numeric-causal-input-audit-v1-20261001,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/artifacts/rbf-original-joint-coupled-forest-GPU4-v3-source-20261001,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-joint-coupled-forest-GPU4-v3-source-20261001,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle/artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001,readonly',
 '--mount','type=bind,src='+str(r/'gates/artifacts/rbf-exclusive-nonretained-action-CPU-v1-20261002')+',dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-exclusive-nonretained-action-CPU-v1-20261002,readonly',
 '--mount','type=bind,src='+str(r/'gates/artifacts/rbf-independent-action-capacity-undecided-software-v1-20261002')+',dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-independent-action-capacity-undecided-software-v1-20261002,readonly',
 '--mount','type=bind,src='+str(r/'gates/artifacts/rbf-independent-exclusive-forest-oracle-software-gate-v1-20261002')+',dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-independent-exclusive-forest-oracle-software-gate-v1-20261002,readonly',
 '--mount','type=bind,src='+str(r/'gates/artifacts/rbf-independent-legal-action-search-software-gate-v1-20261002')+',dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-independent-legal-action-search-software-gate-v1-20261002,readonly',
 '--mount','type=bind,src='+str(r/'gates/artifacts/rbf-independent-runtime-cache203-context-software-v1-20261002')+',dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-independent-runtime-cache203-context-software-v1-20261002,readonly',
 '--mount','type=bind,src='+str(r/'frozen')+',dst=/Volumes/Data/test/recover-before-fuse/source-freezes,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank0.jsonl,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank0.jsonl,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank1.jsonl,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank1.jsonl,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank2.jsonl,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank2.jsonl,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank3.jsonl,dst=/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/predictions-rank3.jsonl,readonly',
 '--entrypoint','python3',image,'/job/job.py']
policy={'kind':'rbf_conditional_ETA_wall_guard_candidate_v1','container_name':r.name,'image':image,
 'resource_mode':'observe_without_added_limits','network':'host','job_root':str(r),'contract_name':'qualification-contract.json',
 'contract_sha256':pins['qualification-contract.json'],'resource_key':'resource_contract','wall_seconds':c['wall_seconds'],'eta_extension':q['eta_extension']}
result=supervise(lease_slot=slot,admission_plan=q['shared_admission'],root=r,command=cmd,policy_template=policy,
 request=dict(p,source_pins=pins),guard_path=r/'conditional_container_wall_guard_candidate.py',
 expected_guard_sha256=pins['conditional_container_wall_guard_candidate.py'])
print(json.dumps(result))
