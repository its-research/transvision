"""Prepare routing-only copies. Never publish, submit, or execute numerical work."""
from pathlib import Path
import ast
import hashlib
import json

BASE = Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
OUT = Path(__file__).resolve().parent

def sha(data):
    return hashlib.sha256(data).hexdigest()

def replace_once(text, before, after):
    assert text.count(before) == 1, before
    return text.replace(before, after)

HELPER = '''
# The queue has two consumers. Bind identity to the actual claimant, not queue order.
A100_QUEUE='9350f33af13a448da8339eb7bea52fdf'
A100_EIGHT='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'
A100_GROUPS={
 '10.100.34.18-A100:gpu0,1,2,3':[
  '34b2e1f1-f1e9-9b47-b959-25a229ad3f8c','61cda1ee-cb79-9c9c-16fe-8e77bc60c51f',
  '805b5ff4-452d-24ef-5ceb-cf0531a9e6dc','1127a71f-f719-b690-0ba8-964a5aae51a1'],
 '10.100.34.18-A100:gpu4,5,6,7':[
  '4c2f5864-985f-a768-63f4-8e018a8722fb','decfb0b5-3433-6a46-d51f-e3e295928133',
  'fb345e2e-e231-9037-fbd3-ba0218db9997','fca4bf43-c561-4454-5a83-74680cf58784']}
def resolve_four_group(plan,worker):
 assert plan['allowed_workers']==sorted(A100_GROUPS)
 assert plan['admitted_A100_physical_UUIDs']==A100_GROUPS
 assert worker in A100_GROUPS,'not an authorized four-A100 worker'
 opposite=next(x for x in A100_GROUPS if x!=worker)
 selected={canonical(x) for x in A100_GROUPS[worker]}
 reserved={canonical(x) for x in A100_GROUPS[opposite]}
 assert len(selected)==len(reserved)==4 and not selected.intersection(reserved)
 return selected,reserved,opposite
def validate_worker_ownership(workers,now,selected=None,task_id=None):
 assert (selected is None)==(task_id is None)
 if selected is not None:assert selected in A100_GROUPS and task_id
 expected=set(A100_GROUPS)|{A100_EIGHT};seen=set();observed=[]
 for row in workers:
  worker=row['id'];queues={q['id'] for q in row.get('queues',[])}
  if A100_QUEUE in queues:assert worker in A100_GROUPS,'unsupported shared-queue consumer'
  if not worker.startswith('10.100.34.18-A100:gpu'):continue
  assert worker in expected and worker not in seen,'unknown or duplicate A100 worker'
  age=(now-datetime.datetime.fromisoformat(row['last_activity_time'])).total_seconds()
  assert 0<=age<120,'stale worker observation'
  if worker in A100_GROUPS:assert A100_QUEUE in queues,'four-GPU queue binding changed'
  active=row.get('task');active=active.get('id') if isinstance(active,dict) else active
  if worker==selected:assert active==task_id,'claimant task differs'
  else:assert not active,'another A100 task is active; preserve it'
  seen.add(worker);observed.append(dict(worker=worker,task=active))
 assert seen==expected,'missing A100 worker evidence'
 return observed
def validate_claim_resources(plan,worker,resources):
 selected,reserved,opposite=resolve_four_group(plan,worker)
 assert resources['selected_worker']==worker
 assert resources['reserved_A100_worker']==opposite
 assert resources['legacy_teacher_reserved_field_role']=='opposite_A100_group_reservation_not_current_teacher_binding'
 devices=resources['devices'];assert len(devices)==4
 assert [r['logical_index'] for r in devices]==list(range(4))
 assert {canonical(r['uuid']) for r in devices}==selected
 assert {canonical(x) for x in resources['teacher_reserved_physical_UUIDs']}==reserved
 assert {canonical(x) for x in resources['reserved_A100_physical_UUIDs']}==reserved
 return True
'''

def main():
    source_path=BASE/'split-bootstrap-current-reservation-20261028.py'
    old=source_path.read_text()
    assert sha(source_path.read_bytes())=='1fdf468df268f00c6233b83bfad63b95e44e00e627d41e295eadbb13f2587d5d'
    new=replace_once(old,'def admit(task,plan,workspace):',HELPER+'\ndef admit(task,plan,workspace):')
    new=replace_once(new," assert os.environ.get('CLEARML_WORKER_ID')==WORKER and plan['worker']==WORKER", " worker_id=os.environ.get('CLEARML_WORKER_ID')\n selected_ids,reserved_ids,reserved_worker=resolve_four_group(plan,worker_id)")
    new=replace_once(new," teacher_ids={canonical(x) for x in mapping[TEACHER_WORKER]};assert len(teacher_ids)==4 and not teacher_ids.intersection(GPU_IDS)\n assert {canonical(x) for x in mapping[WORKER]}==GPU_IDS", " for name,ids in A100_GROUPS.items():assert {canonical(x) for x in mapping[name]}==set(ids)\n # This legacy downstream field reserves the opposite A100 group.\n # It is explicitly not a claim about the current teacher's execution location.\n teacher_ids=reserved_ids")
    # Only admit uses these selected-device checks; preserve fixed globals as history.
    new=replace_once(new,"assert canonical(line.split(',')[0].strip()) not in GPU_IDS", "assert canonical(line.split(',')[0].strip()) not in selected_ids")
    new=replace_once(new,"assert {x['uuid'] for x in devices}==GPU_IDS", "assert {x['uuid'] for x in devices}==selected_ids")
    begin=new.index(" expected={WORKER:task.id,TEACHER_WORKER:RESERVATION_TASK}")
    end=new.index(" return dict(qualification_scope=",begin)
    new=new[:begin]+" observed=validate_worker_ownership(body['data']['workers'],datetime.datetime.now(datetime.timezone.utc),selected=worker_id,task_id=task.id)\n"+new[end:]
    new=replace_once(new,"return dict(qualification_scope='original_four_A100_paired_semantic_audit',", "return dict(selected_worker=worker_id,reserved_A100_worker=reserved_worker,reserved_A100_physical_UUIDs=sorted(reserved_ids),legacy_teacher_reserved_field_role='opposite_A100_group_reservation_not_current_teacher_binding',qualification_scope='original_four_A100_paired_semantic_audit',")
    bootstrap=BASE/'split-bootstrap-either-four-20261029.py'
    write_new(bootstrap,new)
    bootstrap_sha=sha(bootstrap.read_bytes())

    dispatcher_path=BASE/'dispatch_split_current_reservation_once_20261028.py'
    dispatch=dispatcher_path.read_text()
    assert sha(dispatcher_path.read_bytes())=='fac29a8c2740464720a0d2d2e5676a9cf85b5512536091d7a9381ecdc976a76e'
    dispatch=dispatch.replace('split-bootstrap-current-reservation-20261028.py',bootstrap.name).replace('1fdf468df268f00c6233b83bfad63b95e44e00e627d41e295eadbb13f2587d5d',bootstrap_sha)
    begin=dispatch.index(" workers=api('workers','get_all',{})['workers'];")
    end=dispatch.index(" for queue in (Q4,Q8):",begin)
    dispatch=dispatch[:begin]+" import importlib.util\n spec=importlib.util.spec_from_file_location('a100_routing_candidate',C/'"+bootstrap.name+"');routing=importlib.util.module_from_spec(spec);spec.loader.exec_module(routing)\n workers=api('workers','get_all',{})['workers'];routing.validate_worker_ownership(workers,datetime.datetime.now(datetime.timezone.utc))\n prepared.update(worker='actual_claimant_from_allowed_workers',allowed_workers=sorted(routing.A100_GROUPS),admitted_A100_physical_UUIDs=routing.A100_GROUPS,legacy_teacher_reserved_field_role='opposite_A100_group_reservation_not_current_teacher_binding')\n"+dispatch[end:]
    dispatch=replace_once(dispatch,"worker=WORKER,queue=Q4", "worker='actual_claimant_from_allowed_workers',allowed_workers=sorted(routing.A100_GROUPS),queue=Q4")
    dispatcher=BASE/'dispatch_split_either_four_once_20261029.py'
    write_new(dispatcher,dispatch)

    collector_old=(BASE/'collect_split_outputs.py').read_text()
    collector=replace_once(collector_old," assert task.data.last_worker=='10.100.34.18-A100:gpu4,5,6,7'", " import importlib.util\n routing_source=C/'"+bootstrap.name+"';assert sha(routing_source)=='"+bootstrap_sha+"'==sub['bootstrap_sha256']\n spec=importlib.util.spec_from_file_location('a100_routing_candidate',routing_source);route=importlib.util.module_from_spec(spec);spec.loader.exec_module(route)\n route.validate_claim_resources(sub['plan'],task.data.last_worker,json.loads(Path(byname['resources']['path']).read_bytes()))")
    collector_path=BASE/'collect_split_either_four_outputs_20261029.py'
    write_new(collector_path,collector)

    before={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(old).body if isinstance(n,ast.FunctionDef)}
    after={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(new).body if isinstance(n,ast.FunctionDef)}
    changed=[k for k in before if before[k]!=after[k]];assert changed==['admit'],changed
    for text in (new,dispatch,collector):compile(text,'candidate','exec')
    result={'original_bootstrap':str(source_path),'original_bootstrap_sha256':sha(source_path.read_bytes()),'changed_existing_bootstrap_functions':changed,'all_other_existing_bootstrap_functions_AST_identical':True,'published_job_and_namespace_unchanged':True,'numerical_sources_inputs_budgets_tolerances_unchanged':True,'single_original_submission_marker_and_lock_retained':True,'created_task':False,'submitted':False,'local_controls_pending':True,'files':[{'path':str(p),'sha256':sha(p.read_bytes())} for p in (bootstrap,dispatcher,collector_path)]}
    write_new(OUT/'candidate-preparation.json',json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

def write_new(path,text):
    with path.open('x') as stream:stream.write(text)

if __name__=='__main__':main()
