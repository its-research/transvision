"""In-memory HTTP fixture through actual collector, file SHA and process reader.
No network requests, Task queries, child launch, numerical oracle or real reports.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import urllib.request
import collect_single_pass_supervised_outputs as collector
import single_pass_supervised_process_contract as process

digest=lambda b:hashlib.sha256(b).hexdigest()
encode=lambda v:json.dumps(v).encode()
expected=dict(task_id='task',worker_id='worker',submission_script_SHA256='b'*64,
    input_manifest_SHA256='c'*64,source_closure_SHA256=digest(b'{}'),sequence_id='0087',
    container_image=collector.load_transport().IMAGE,driver_SHA256=process.DRIVER_SHA,
    supervisor_SHA256=process.SUPERVISOR_SHA,python_executable='/python',
    child_output_directory='/attempt/sequence-output')
binding=dict(expected,kind='teacher_single_pass_ClearML_supervised_Task_observation_v1',
    actual_driver_SHA256=process.DRIVER_SHA,task_status='completed',
    observed_at='2026-11-02T00:01:01+00:00',source_observation_independent_of_producer_report=True,
    physical_resource_admission_passed=True,new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
    Docker_terminal_state_claimed=False,automatic_retry=False)
start=dict(kind='teacher_single_pass_supervised_child_start_v1',sequence_id='0087',
    actual_driver_SHA256=process.DRIVER_SHA,supervisor_SHA256=process.SUPERVISOR_SHA,
    automatic_retry=False,pid=123,spawn_requested_at='2026-11-02T00:00:00+00:00',
    child_observed_at='2026-11-02T00:00:01+00:00',python_executable='/python')
terminal=dict(start,kind='teacher_single_pass_supervised_child_terminal_v1',
    supervisor_finished_observing_at='2026-11-02T00:01:00+00:00',process_terminal_observed=True,
    exit_code=0,supervisor_observation_failure=None,driver_source_SHA_rechecked=True,
    child_output_directory='/attempt/sequence-output',Docker_container_terminal_state_observed=False,
    child_start_exact_instant_not_claimed=True,new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
    scientific_acceptance=False,supervisor_wall_seconds=60)
admission=dict(purpose='independent_teacher_single_pass_numeric',container_image=expected['container_image'],
    resource_admission_passed=True,input_manifest_sha256=expected['input_manifest_SHA256'],
    single_pass_source_closure_sha256=expected['source_closure_SHA256'],
    new_CPU_RAM_thread_affinity_or_GPU_limits_added=False)
report=dict(kind='mixed_teacher_single_pass_independent_targets_v1',sequence_id='0087',
    actual_single_pass_driver_SHA256=process.DRIVER_SHA,manifest_sha256=expected['input_manifest_SHA256'],
    single_pass_source_closure_SHA256=expected['source_closure_SHA256'],
    resource_admission_SHA256=digest(encode(admission)))
payload={name:b'synthetic placeholder' for name in collector.load_transport().REQUIRED}
payload.update({'source-lock.json':b'{}','resource-admission.json':encode(admission),
    'single-pass-independent-targets.json':encode(report),'child-start.json':encode(start),
    'process.json':encode(terminal),'execution.json':encode(dict(sequence='0087',
        protocol='mixed_teacher_single_pass_v1',failure=None,automatic_retry=False,wall_seconds=50))})
files=[dict(path=name,bytes=len(raw),sha256=digest(raw),registered_artifact=dict(
    task_id='task',key=name,bytes=len(raw),sha256=digest(raw),
    url='http://10.100.34.118:8081/test/'+name)) for name,raw in sorted(payload.items())]
plan=dict(kind='teacher_single_pass_supervised_outputs_readback_plan_v1',expected=expected,
    terminal_observation=binding,inventory=dict(kind='teacher_single_pass_registered_small_outputs_v1',
        task_id='task',sequence_id='0087',files=files),
    registration_snapshot_observed_at='2026-11-02T00:01:02+00:00',new_attempt_authorized=True,HTTP_headers={})

class Response(io.BytesIO):
    status=200
    headers={'Content-Encoding':'identity'}
class Opener:
    def __init__(self,changed=None):self.changed=changed
    def open(self,request,timeout):
        name=request.full_url.removeprefix('http://10.100.34.118:8081/test/')
        raw=payload[name]
        if name==self.changed:raw=raw[:-1]
        return Response(raw)

original=urllib.request.build_opener
passed=[]
try:
    with tempfile.TemporaryDirectory(prefix='rbf-supervised-collector-synthetic-') as directory:
        root=Path(directory)
        urllib.request.build_opener=lambda *a:Opener()
        proof=collector.collect(plan,root/'positive')
        assert proof['saved_files']==11 and proof['saved_bytes_SHA_rechecked']
        assert proof['Docker_terminal_state_validated'] is False
        for index,mode in enumerate(('truncated_process','wrong_worker','failed_task','missing_start')):
            p=copy.deepcopy(plan)
            urllib.request.build_opener=lambda *a:Opener('process.json' if mode=='truncated_process' else None)
            if mode=='wrong_worker':p['terminal_observation']['worker_id']='other'
            elif mode=='failed_task':p['terminal_observation']['task_status']='failed'
            elif mode=='missing_start':p['inventory']['files']=[x for x in files if x['path']!='child-start.json']
            try:collector.collect(p,root/('negative-'+str(index)))
            except (AssertionError,ValueError,KeyError):passed.append(mode)
            else:raise AssertionError('accepted '+mode)
        assert (root/'negative-0/failure.json').is_file()
        assert (root/'negative-0/process.json').is_file()
finally:urllib.request.build_opener=original
result=dict(collector_SHA256=digest(Path(collector.__file__).read_bytes()),
    supervised_transport_SHA256=digest(Path(collector.load_transport().__file__).read_bytes()),
    in_memory_HTTP_to_saved11_files_to_process_reader_positive_passed=True,
    negative_controls=passed,partial_failure_evidence_preserved=True,
    actual_network_requests=0,actual_Task_queries=0,actual_child_launches=0,
    synthetic_reports_not_numerically_validated=True,real_runtime_or_scientific_acceptance=False)
with Path('supervised-collector-integration-controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
