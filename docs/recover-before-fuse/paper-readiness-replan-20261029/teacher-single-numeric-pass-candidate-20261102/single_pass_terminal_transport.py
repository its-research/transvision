"""Linux saved-byte/terminal-binding component, not a collector or Task dispatcher.

`expected` must come from independent submission/container observations, never
from the producer report itself. A successful return does not qualify numerics.
"""
import datetime
import hashlib
import json
import math
from pathlib import Path

IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
DRIVER_SHA='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
REQUIRED={'single-pass-independent-targets.json','execution.json','resource-admission.json',
          'source-lock.json','single-pass-evidence/candidate-report.json',
          'single-pass-evidence/candidate-requests.bin','single-pass-evidence/candidate-results.bin',
          'single-pass-evidence/single-pass-protocol.json'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def instant(value):
    result=datetime.datetime.fromisoformat(value.replace('Z','+00:00'))
    assert result.tzinfo is not None
    return result

def terminal(binding,expected):
    assert binding['kind']=='teacher_single_pass_independent_terminal_observation_v1'
    for key in ('task_id','container_id','worker_id','submission_script_SHA256',
                'input_manifest_SHA256','source_closure_SHA256','sequence_id'):
        assert binding[key]==expected[key]
    assert len(binding['container_id'])==64
    assert binding['submission_script_SHA256']==expected['submission_script_SHA256']
    assert binding['actual_driver_SHA256']==DRIVER_SHA
    assert binding['container_image']==IMAGE==expected['container_image']
    assert binding['task_status']=='completed'
    state=binding['container_state']
    assert state['Status']=='exited' and type(state['ExitCode']) is int and state['ExitCode']==0
    for key in ('Running','Paused','Restarting','OOMKilled','Dead'):assert state[key] is False
    assert state['Error']=='' and state['Pid']==0
    start=instant(state['StartedAt']);end=instant(state['FinishedAt'])
    assert start==instant(expected['actual_started_at']) and end>=start
    assert instant(binding['observed_at'])>=end
    assert binding['process_execution_count']==1 and type(binding['process_execution_count']) is int
    assert binding['automatic_retry'] is False
    assert binding['source_observation_independent_of_producer_report'] is True
    assert binding['physical_resource_admission_passed'] is True
    assert binding['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    return (end-start).total_seconds()

def verify_saved(root,inventory,binding,expected):
    root=Path(root).absolute()
    assert not any(p.is_symlink() for p in (root,*root.parents))
    wall=terminal(binding,expected)
    assert inventory['kind']=='teacher_single_pass_registered_small_outputs_v1'
    assert inventory['task_id']==expected['task_id']
    assert inventory['sequence_id']==expected['sequence_id']
    files=inventory['files'];assert type(files) is list and files
    names=[r['path'] for r in files]
    assert len(names)==len(set(names)) and REQUIRED<=set(names)
    for item in files:
        relative=Path(item['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        path=root/relative
        assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
        assert type(item['bytes']) is int and item['bytes']>=0
        assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256']
        registered=item['registered_artifact']
        assert registered['task_id']==expected['task_id']
        assert registered['bytes']==item['bytes'] and registered['sha256']==item['sha256']
    read=lambda name:json.loads((root/name).read_bytes())
    report=read('single-pass-independent-targets.json');execution=read('execution.json')
    assert report['sequence_id']==execution['sequence']==expected['sequence_id']
    assert report['kind']=='mixed_teacher_single_pass_independent_targets_v1'
    assert execution['protocol']=='mixed_teacher_single_pass_v1'
    assert execution['failure'] is None and execution['automatic_retry'] is False
    seconds=execution['wall_seconds']
    assert type(seconds) in (int,float) and math.isfinite(seconds) and 0<=seconds<=wall
    assert report['actual_single_pass_driver_SHA256']==DRIVER_SHA
    assert report['manifest_sha256']==expected['input_manifest_SHA256']
    assert report['single_pass_source_closure_SHA256']==expected['source_closure_SHA256']
    assert sha(root/'source-lock.json')==expected['source_closure_SHA256']
    assert sha(root/'resource-admission.json')==report['resource_admission_SHA256']
    admission=read('resource-admission.json')
    assert admission['purpose']=='independent_teacher_single_pass_numeric'
    assert admission['input_manifest_sha256']==expected['input_manifest_SHA256']
    assert admission['single_pass_source_closure_sha256']==expected['source_closure_SHA256']
    assert admission['container_image']==IMAGE and admission['resource_admission_passed'] is True
    assert admission['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    # Recheck saved bytes after interpreting every report; no producer-supplied
    # successful flag substitutes for the registered artifact bindings above.
    for item in files:
        path=root/item['path'];assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256']
    return dict(kind='teacher_single_pass_saved_transport_fields_v1',
        task_id=expected['task_id'],sequence_id=expected['sequence_id'],
        saved_files=len(files),container_wall_seconds=wall,
        sequence_driver_wall_seconds=seconds,saved_bytes_SHA_rechecked=True,
        externally_supplied_terminal_binding_validated=True,
        numerical_oracles_executed=False,full_teacher_scientific_acceptance=False,
        original_five_scope_join_still_required=True,priority_training_admitted=False)
