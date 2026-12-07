"""Frozen formula comparison and synthetic resource rejection controls only."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,time,uuid
ROOT=Path('/home/lbin/rbf-single-pass-resource-contract-controls-20261102')
path=ROOT/'single_pass_whole_host_resource_contract.py'
raw=path.read_bytes();compile(raw,str(path),'exec')
spec=importlib.util.spec_from_file_location('single_pass_resource_predicates',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
old=(ROOT/'original-bootstrap-source-only.py').read_bytes()
assert hashlib.sha256(old).hexdigest()=='711b05277b6b5f48e8a1358176a71678f89740a79ceecb34160cd1f7b9020262'
tree=ast.parse(old)
names=('retained','missing','concurrent_peak','required')
assignments=[]
for name in names:
 found=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and len(n.targets)==1
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name]
 assert len(found)==1,name
 assignments.append(found[0])
formula=compile(ast.fix_missing_locations(ast.Module(body=assignments,type_ignores=[])),
                '<original-source-storage-formula-only>','exec')
manifest=Path('/home/lbin/rbf-native0087-full-entry-preparation-20261102/base/candidate-input-manifest.json')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==m.MANIFEST
rows=[r for r in json.loads(manifest.read_bytes())['rows'] if r['sequence_id']!='0087']
for count in (1,8,45):
 selected=rows[:count];reused=[selected[0]['sequence_id']];runtime=1234567
 ns=dict(rows=selected,archive_roots={sid:'synthetic-verified-path' for sid in reused},
         runtime_bytes=runtime,width=8,full=True,RESERVE=m.RESERVE,FULL_FREE=m.FULL_FREE)
 exec(formula,ns)
 plan=m.storage(selected,runtime,reused)
 assert plan['all_retained_sequence_bytes']==ns['retained']
 assert plan['missing_archive_bytes']==ns['missing']
 assert plan['eight_concurrent_input_peak_bytes']==ns['concurrent_peak']
 assert plan['required_free_bytes']==ns['required']
plan=m.storage(rows,1234567,[rows[0]['sequence_id']])
mapping={str(i):'GPU-'+str(uuid.UUID(int=i+1)) for i in range(8)}
authority=dict(worker_id=m.WORKER,task_id='synthetic-task',parallel_sequences=8,
 manifest_sha256=m.MANIFEST,source_closure_sha256='a'*64,
 semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],automatic_retry=False,
 new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
 frozen_container_reference='registry/frozen@'+m.IMAGE,
 physical_identity_basis='device_minor',expected_host_uuid_by_minor=mapping)
snapshot=dict(kind='teacher_single_pass_live_whole_host_resource_observation_v1',
 worker_id=m.WORKER,task_id='synthetic-task',configured_container_reference=authority['frozen_container_reference'],
 visible_index_UUIDs={str(i):mapping[str(7-i)] for i in range(8)},proc_device_minor_UUIDs=mapping,
 active_GPU_compute_UUIDs=[],peer_workers=[dict(id=worker,task_id='synthetic-task' if worker==m.WORKER else None)
 for worker in sorted(m.PEERS)],machine_architecture='x86_64',numpy_version='1.26.4',
 CPU_affinity=list(range(8)),available_RAM=64*1024**3,work_filesystem_is_separate_from_root=True,
 work_path_writable=True,work_free_bytes=plan['required_free_bytes']+1024,
 resource_settings_modified_by_observer=False,observed_epoch=time.time())
def run(s,a,p):
 return m.validate(s,a,p,manifest_sha256=m.MANIFEST,closure_sha256='a'*64,
                   rows=rows,runtime_unpacked_bytes=1234567,already_verified_archives=[rows[0]['sequence_id']])
assert run(snapshot,authority,plan)['resource_admission_passed'] is True
cases=[
 ('worker','s',('worker_id',),'wrong'),
 ('proc_UUID','s',('proc_device_minor_UUIDs','0'),'GPU-'+str(uuid.UUID(int=99))),
 ('visible_UUID','s',('visible_index_UUIDs','0'),'GPU-'+str(uuid.UUID(int=99))),
 ('active_GPU','s',('active_GPU_compute_UUIDs',),[mapping['0']]),
 ('RAM','s',('available_RAM',),64*1024**3-1),
 ('disk_floor','s',('work_free_bytes',),plan['required_free_bytes']),
 ('numpy','s',('numpy_version',),'other'),
 ('CPU_affinity','s',('CPU_affinity',),list(range(7))),
 ('root_filesystem','s',('work_filesystem_is_separate_from_root',),False),
 ('modified_settings','s',('resource_settings_modified_by_observer',),True),
 ('stale_observation','s',('observed_epoch',),time.time()-31),
 ('parallel_width','a',('parallel_sequences',),4),
 ('wrong_closure','a',('source_closure_sha256',),'b'*64),
 ('wrong_identity_basis','a',('physical_identity_basis',),'inventory_index_equals_minor'),
 ('relaxed_semantic','a',('semantic_ATOL_RTOL',),[1e-7,1e-7]),
 ('cleanup_credit','p',('hypothetical_cleanup_credit_bytes',),1),
 ('altered_capacity_formula','p',('required_free_bytes',),plan['required_free_bytes']+1),
]
rejected=[]
for name,group,keys,value in cases:
 objects=copy.deepcopy(dict(s=snapshot,a=authority,p=plan));cursor=objects[group]
 for key in keys[:-1]:cursor=cursor[key]
 cursor[keys[-1]]=value
 try:run(objects['s'],objects['a'],objects['p'])
 except (AssertionError,KeyError,ValueError):rejected.append(name)
 else:raise AssertionError(name)
for mode in ('foreign_peer','missing_peer'):
 changed=copy.deepcopy(snapshot)
 if mode=='missing_peer':changed['peer_workers'].pop()
 else:next(row for row in changed['peer_workers'] if row['id']!=m.WORKER)['task_id']='foreign'
 try:run(changed,authority,plan)
 except AssertionError:rejected.append(mode)
 else:raise AssertionError(mode)
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 original_storage_formula_source_SHA256=hashlib.sha256(old).hexdigest(),
 original_formula_assignment_AST_executed_for_1_8_45_rows=True,original_bootstrap_imported=False,
 synthetic_reordered_container_UUIDs_accepted_without_index_minor_assumption=True,
 synthetic_resource_positive=True,negative_controls=rejected,actual_live_resources_queried=False,
 actual_resource_or_execution_authority_qualified=False,actual_numeric_or_models_executed=False,
 existing_tasks_modified=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
