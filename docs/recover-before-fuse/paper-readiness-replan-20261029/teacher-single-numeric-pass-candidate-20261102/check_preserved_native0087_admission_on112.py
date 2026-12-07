"""Synthetic receipt joins using sealed baseline bytes; never an actual admission."""
from pathlib import Path
import copy,hashlib,importlib.util,json,tempfile
ROOT=Path('/home/lbin/rbf-preserved-native0087-receipt-controls-v2-20261102')
source=ROOT/'read_preserved_native0087_admission.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('preserved_native0087_receipt_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
root=Path(tempfile.mkdtemp(prefix='synthetic-not-real-qualification-',dir=ROOT))
baseline=Path('/home/lbin/rbf-teacher-single-numeric-pass-source-candidate-20261102/output/once')
payloads={name:b'{}' for name in m.REQUIRED}
def encoded(value):return json.dumps(value,sort_keys=True).encode()
target='attempt/sequence-output/single-pass-independent-targets.json'
payloads['resource-admission.json']=encoded(dict(synthetic_resource_admission=True))
payloads[target]=encoded(dict(kind='mixed_teacher_single_pass_independent_targets_v1',
 actual_single_pass_driver_SHA256=m.DRIVER,single_pass_source_closure_SHA256=m.CLOSURE,
 resource_admission_SHA256=hashlib.sha256(payloads['resource-admission.json']).hexdigest()))
pspec=importlib.util.spec_from_file_location('original_process_fixture_contract',ROOT/'single_pass_supervised_process_contract.py')
pm=importlib.util.module_from_spec(pspec);pspec.loader.exec_module(pm)
child_start=dict(kind='teacher_single_pass_supervised_child_start_v1',sequence_id='0087',pid=123,
 spawn_requested_at='2026-11-02T00:00:00.100000Z',child_observed_at='2026-11-02T00:00:00.200000Z',
 actual_driver_SHA256=m.DRIVER,supervisor_SHA256=pm.SUPERVISOR_SHA,
 python_executable='/usr/bin/python3.12',automatic_retry=False)
child_terminal=dict(kind='teacher_single_pass_supervised_child_terminal_v1',sequence_id='0087',pid=123,
 spawn_requested_at=child_start['spawn_requested_at'],supervisor_finished_observing_at='2026-11-02T00:00:01Z',
 supervisor_wall_seconds=1.0,process_terminal_observed=True,exit_code=0,
 supervisor_observation_failure=None,automatic_retry=False,actual_driver_SHA256=m.DRIVER,
 supervisor_SHA256=pm.SUPERVISOR_SHA,driver_source_SHA_rechecked=True,
 child_output_directory='/output/attempt/sequence-output',Docker_container_terminal_state_observed=False,
 child_start_exact_instant_not_claimed=True,new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
 scientific_acceptance=False)
process_fields=pm.validate(child_start,child_terminal,dict(sequence_id='0087',driver_SHA256=m.DRIVER,
 supervisor_SHA256=pm.SUPERVISOR_SHA,python_executable='/usr/bin/python3.12',
 child_output_directory='/output/attempt/sequence-output',independent_observed_at='2026-11-02T00:00:02Z'))
payloads['attempt/child-start.json']=encoded(child_start)
payloads['attempt/process.json']=encoded(child_terminal)
payloads['attempt/sequence-output/execution.json']=encoded(dict(sequence='0087',failure=None,automatic_retry=False,wall_seconds=0.9))
proof=dict(kind='single_pass_actual_native0087_driver_against_sealed_baseline_fields_v1',
 events=20,labels=17307,complete_ordered_original_input_and_result_bytes_equal=True,
 original_complete_trajectory_result_equal_except_elapsed=True,
 semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
 checked_source_native_factor_report=dict(sequence_id='0087',events=20,labels=17307,factor_rows=442,
 database_sha256='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'),
 target_report_SHA256=hashlib.sha256(payloads[target]).hexdigest(),process_observation=process_fields)
payloads['native0087-readback.json']=encoded(proof)
payloads['qualification-start.json']=encoded(dict(scope=m.SCOPE,plan_SHA256=m.PLAN,
 authorization_SHA256=m.GRANT,automatic_retry=False))
payloads['qualification-terminal.json']=encoded(dict(scope=m.SCOPE,numeric_exit=0,reader_exit=0,
 failure=None,automatic_retry=False,full46_teacher_accepted=False,live_task_switch_authorized=False,
 priority_training_admitted=False,formal_resource_comparison=False))
for name in ('supervisor-exit.json','reader-exit.json'):
 payloads[name]=encoded(dict(exit_code=0,automatic_retry=False))
prefix='attempt/sequence-output/single-pass-evidence/candidate-'
for suffix in ('requests.bin','results.bin'):
 payloads[prefix+suffix]=(baseline/('baseline-numeric-'+suffix)).read_bytes()
complete=dict(launch=dict(docker_exit=0,CID='1'*64,image=m.IMAGE,
 actual_started_UTC='2026-11-02T00:00:00Z'),state=dict(StartedAt='2026-11-02T00:00:00Z',
 Status='exited',Running=False,ExitCode=0,OOMKilled=False,Dead=False,FinishedAt='2026-11-02T00:00:02Z'),
 large_inputs_not_transferred_or_deleted=True,full46_teacher_accepted=False,qualification_proof=proof)
expected=dict(qualification_plan_SHA256=m.PLAN,qualification_grant_SHA256=m.GRANT,
 qualification_controller_SHA256=m.CONTROLLER,qualification_entry_SHA256=m.ENTRY,
 qualification_reader_SHA256=m.READER,CID='1'*64,actual_started_UTC='2026-11-02T00:00:00Z')
def save(bodies,receipt):
 files=[]
 for name,body in bodies.items():
  path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(body)
  files.append(dict(name=name,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
 (root/'saved-files-SHA-readback-on112.json').write_bytes(encoded(dict(all_saved_files_SHA_verified_on112=True,files=files)))
 (root/'complete-collection.json').write_bytes(encoded(receipt))
 result=copy.deepcopy(expected)
 result.update(complete_collection_SHA256=m.digest(root/'complete-collection.json'),
 saved_files_receipt_SHA256=m.digest(root/'saved-files-SHA-readback-on112.json'))
 return result
pins=save(payloads,complete)
assert m.validate(root,pins)['new_execution_or_publication_authorized'] is False
cases=[
 ('wrong_CID','receipt',('launch','CID'),'2'*64),
 ('wrong_image','receipt',('launch','image'),'sha256:wrong'),
 ('running_container','receipt',('state','Running'),True),
 ('failed_container','receipt',('state','ExitCode'),1),
 ('OOM_killed','receipt',('state','OOMKilled'),True),
 ('wrong_start','receipt',('state','StartedAt'),'2026-11-01T00:00:00Z'),
 ('full46_claim','receipt',('full46_teacher_accepted',),True),
 ('helper_only_kind','native0087-readback.json',('kind',),'old_helper_control'),
 ('labels','native0087-readback.json',('labels',),17306),
 ('factor_rows','native0087-readback.json',('checked_source_native_factor_report','factor_rows'),441),
 ('relaxed_tolerance','native0087-readback.json',('semantic_ATOL_RTOL',),[1e-7,1e-7]),
 ('wrong_plan','qualification-start.json',('plan_SHA256',),'0'*64),
 ('wrong_grant','qualification-start.json',('authorization_SHA256',),'0'*64),
 ('failed_reader','qualification-terminal.json',('reader_exit',),1),
 ('boolean_exit','qualification-terminal.json',('reader_exit',),False),
 ('switch_claim','qualification-terminal.json',('live_task_switch_authorized',),True),
 ('failed_supervised_child','attempt/process.json',('exit_code',),1),
 ('different_child_PID','attempt/process.json',('pid',),124),
 ('wrong_child_interpreter','attempt/child-start.json',('python_executable',),'/other/python'),
 ('child_before_container','attempt/child-start.json',('spawn_requested_at',),'2026-11-01T23:59:59Z'),
]
rejected=[]
for name,where,keys,value in cases:
 bodies=copy.deepcopy(payloads);receipt=copy.deepcopy(complete)
 obj=receipt if where=='receipt' else json.loads(bodies[where])
 cursor=obj
 for key in keys[:-1]:cursor=cursor[key]
 cursor[keys[-1]]=value
 if where!='receipt':
  bodies[where]=encoded(obj)
  if where=='native0087-readback.json':receipt['qualification_proof']=obj
 pins=save(bodies,receipt) # Repin bytes to exercise semantic gates, not stale SHA alone.
 try:m.validate(root,pins)
 except (AssertionError,KeyError,ValueError):rejected.append(name)
 else:raise AssertionError(name)
bodies=copy.deepcopy(payloads);key=prefix+'results.bin'
bodies[key]=bytes([bodies[key][0]^1])+bodies[key][1:]
try:m.validate(root,save(bodies,complete))
except AssertionError:rejected.append('repinned_changed_original_result_stream')
else:raise AssertionError('changed label values accepted')
pins=save(payloads,complete);pins['qualification_controller_SHA256']='0'*64
try:m.validate(root,pins)
except AssertionError:rejected.append('unbound_controller_source')
else:raise AssertionError('controller source accepted')
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 compile_and_import_passed=True,synthetic_complete_receipt_protocol_positive=True,
 baseline_stream_bytes_reused_not_recomputed=True,negative_controls=rejected,
 actual_native0087_entry_qualification_executed=False,actual_qualification_receipts_admitted=False,
 actual_Task_or_Docker_queried=False,actual_numeric_or_model_execution=False,
 new_execution_or_switch_or_publication_authorized=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
