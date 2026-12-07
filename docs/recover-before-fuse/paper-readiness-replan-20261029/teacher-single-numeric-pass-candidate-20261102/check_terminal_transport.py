"""Synthetic Linux terminal/saved-byte controls; never real Task acceptance."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import single_pass_terminal_transport as t

expected=dict(task_id='task',container_id='a'*64,worker_id='worker',
    submission_script_SHA256='b'*64,input_manifest_SHA256='c'*64,
    source_closure_SHA256='',sequence_id='0087',container_image=t.IMAGE,
    actual_started_at='2026-11-02T00:00:00+00:00')
closure=b'{}'
expected['source_closure_SHA256']=hashlib.sha256(closure).hexdigest()
state=dict(Status='exited',ExitCode=0,Running=False,Paused=False,Restarting=False,
    OOMKilled=False,Dead=False,Error='',Pid=0,StartedAt=expected['actual_started_at'],
    FinishedAt='2026-11-02T00:01:00+00:00')
binding=dict(expected,kind='teacher_single_pass_independent_terminal_observation_v1',
    actual_driver_SHA256=t.DRIVER_SHA,task_status='completed',container_state=state,
    observed_at='2026-11-02T00:01:01+00:00',process_execution_count=1,
    automatic_retry=False,source_observation_independent_of_producer_report=True,
    physical_resource_admission_passed=True,new_CPU_RAM_thread_affinity_or_GPU_limits_added=False)
assert t.terminal(binding,expected)==60
cases=[('task_id','other'),('container_id','d'*64),('worker_id','other'),
    ('submission_script_SHA256','d'*64),('input_manifest_SHA256','d'*64),
    ('source_closure_SHA256','d'*64),('sequence_id','0000'),('actual_driver_SHA256','d'*64),
    ('container_image','other'),('task_status','in_progress'),('process_execution_count',2),
    ('process_execution_count',True),('automatic_retry',True),
    ('source_observation_independent_of_producer_report',False),
    ('physical_resource_admission_passed',False),
    ('new_CPU_RAM_thread_affinity_or_GPU_limits_added',True),
    ('observed_at','2026-11-01T00:00:00+00:00')]
passed=[]
def reject(name,call):
    try:call()
    except (AssertionError,KeyError,ValueError):passed.append(name)
    else:raise AssertionError('accepted '+name)
for key,value in cases:
    b=copy.deepcopy(binding);b[key]=value
    reject(key,lambda:t.terminal(b,expected))
for key,value in [('Status','running'),('ExitCode',1),('ExitCode',False),('Running',True),
    ('Paused',True),('Restarting',True),('OOMKilled',True),('Dead',True),('Error','failure'),
    ('Pid',1),('StartedAt','2026-11-02T00:00:01+00:00'),
    ('FinishedAt','2026-11-01T00:00:00+00:00')]:
    b=copy.deepcopy(binding);b['container_state'][key]=value
    reject('state.'+key,lambda:t.terminal(b,expected))
with tempfile.TemporaryDirectory(prefix='rbf-terminal-synthetic-') as directory:
    root=Path(directory)
    admission=dict(purpose='independent_teacher_single_pass_numeric',
        input_manifest_sha256=expected['input_manifest_SHA256'],
        single_pass_source_closure_sha256=expected['source_closure_SHA256'],
        container_image=t.IMAGE,resource_admission_passed=True,
        new_CPU_RAM_thread_affinity_or_GPU_limits_added=False)
    admission_bytes=json.dumps(admission).encode()
    report=dict(kind='mixed_teacher_single_pass_independent_targets_v1',sequence_id='0087',
        actual_single_pass_driver_SHA256=t.DRIVER_SHA,
        manifest_sha256=expected['input_manifest_SHA256'],
        single_pass_source_closure_SHA256=expected['source_closure_SHA256'],
        resource_admission_SHA256=hashlib.sha256(admission_bytes).hexdigest())
    payload={name:b'synthetic' for name in t.REQUIRED}
    payload.update({'source-lock.json':closure,'resource-admission.json':admission_bytes,
        'single-pass-independent-targets.json':json.dumps(report).encode(),
        'execution.json':json.dumps(dict(sequence='0087',protocol='mixed_teacher_single_pass_v1',
            failure=None,automatic_retry=False,wall_seconds=50)).encode()})
    files=[]
    for name,raw in payload.items():
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
        digest=hashlib.sha256(raw).hexdigest()
        files.append(dict(path=name,bytes=len(raw),sha256=digest,
            registered_artifact=dict(task_id='task',bytes=len(raw),sha256=digest)))
    inventory=dict(kind='teacher_single_pass_registered_small_outputs_v1',task_id='task',
        sequence_id='0087',files=files)
    result=t.verify_saved(root,inventory,binding,expected)
    assert result['full_teacher_scientific_acceptance'] is False
    for name,mutate in [
        ('missing_output',lambda i:i['files'].pop()),
        ('duplicate_output',lambda i:i['files'].append(i['files'][0])),
        ('wrong_task',lambda i:i.update(task_id='other')),
        ('wrong_registered_task',lambda i:i['files'][0]['registered_artifact'].update(task_id='other')),
        ('wrong_registered_digest',lambda i:i['files'][0]['registered_artifact'].update(sha256='e'*64)),
        ('traversal',lambda i:i['files'][0].update(path='../outside')),
    ]:
        i=copy.deepcopy(inventory);mutate(i)
        reject(name,lambda:t.verify_saved(root,i,binding,expected))
    path=root/'source-lock.json';path.write_bytes(b'{ }')
    reject('saved_bytes_changed',lambda:t.verify_saved(root,inventory,binding,expected))
out=dict(terminal_component_SHA256=t.sha(Path(t.__file__)),
    synthetic_terminal_and_saved_output_positive_passed=True,
    negative_controls=passed,negative_controls_passed=len(passed),
    real_Task_container_or_registered_artifacts_queried=False,
    real_numeric_or_model_executed=False,full_runtime_or_scientific_acceptance=False)
with Path('terminal-controls.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps(out))
