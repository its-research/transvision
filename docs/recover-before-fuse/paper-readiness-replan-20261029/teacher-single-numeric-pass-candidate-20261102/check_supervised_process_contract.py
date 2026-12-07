"""Synthetic process-identity controls, no child launch or numerical replay."""
import copy
import hashlib
import json
from pathlib import Path
import single_pass_supervised_process_contract as c

expected=dict(sequence_id='0087',driver_SHA256=c.DRIVER_SHA,supervisor_SHA256=c.SUPERVISOR_SHA,
    independent_observed_at='2026-11-02T00:01:01+00:00',python_executable='/python',
    child_output_directory='/attempt/sequence-output')
start=dict(kind='teacher_single_pass_supervised_child_start_v1',sequence_id='0087',
    actual_driver_SHA256=c.DRIVER_SHA,supervisor_SHA256=c.SUPERVISOR_SHA,
    automatic_retry=False,pid=123,spawn_requested_at='2026-11-02T00:00:00+00:00',
    child_observed_at='2026-11-02T00:00:01+00:00',python_executable='/python')
terminal=dict(start,kind='teacher_single_pass_supervised_child_terminal_v1',
    supervisor_finished_observing_at='2026-11-02T00:01:00+00:00',process_terminal_observed=True,
    exit_code=0,supervisor_observation_failure=None,driver_source_SHA_rechecked=True,
    child_output_directory='/attempt/sequence-output',Docker_container_terminal_state_observed=False,
    child_start_exact_instant_not_claimed=True,new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
    scientific_acceptance=False,supervisor_wall_seconds=60)
assert c.validate(start,terminal,expected)['Docker_terminal_state_validated'] is False
passed=[]
cases=[('sequence_id','0000'),('actual_driver_SHA256','a'*64),('supervisor_SHA256','a'*64),
    ('pid',124),('pid',True),('automatic_retry',True),('process_terminal_observed',False),
    ('exit_code',1),('exit_code',False),('supervisor_observation_failure','PermissionError'),
    ('driver_source_SHA_rechecked',False),('child_output_directory','/other'),
    ('Docker_container_terminal_state_observed',True),('child_start_exact_instant_not_claimed',False),
    ('new_CPU_RAM_thread_affinity_or_GPU_limits_added',True),('scientific_acceptance',True),
    ('supervisor_wall_seconds',float('nan')),('supervisor_wall_seconds',-1),
    ('supervisor_finished_observing_at','2026-11-01T00:00:00+00:00'),
    ('supervisor_finished_observing_at','2026-11-03T00:00:00+00:00')]
for key,value in cases:
    bad=copy.deepcopy(terminal);bad[key]=value
    try:c.validate(start,bad,expected)
    except (AssertionError,ValueError,KeyError):passed.append(key)
    else:raise AssertionError('accepted '+key)
result=dict(source_SHA256=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(),
    synthetic_positive_passed=True,negative_controls=passed,negative_controls_passed=len(passed),
    actual_child_launches=0,actual_Task_queries=0,numerical_or_model_execution=False,
    real_supervisor_or_runtime_qualified=False)
with Path('supervised-process-controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
