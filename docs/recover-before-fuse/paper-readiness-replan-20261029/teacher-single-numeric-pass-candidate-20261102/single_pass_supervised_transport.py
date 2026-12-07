"""ClearML supervised-child saved-output protocol, distinct from Docker inspect.

Requires externally submission-bound Task observations and registered file SHA.
No numerical acceptance, GPU masking, resource mutation or Task actions.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
DRIVER_SHA='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
PROCESS_READER_SHA='5784262a3615994dd05efb3f9c46776105d048a5854eeb54f127a5a564fd307a'
REQUIRED={'single-pass-independent-targets.json','execution.json','resource-admission.json',
    'source-lock.json','single-pass-evidence/candidate-report.json',
    'single-pass-evidence/candidate-requests.bin','single-pass-evidence/candidate-results.bin',
    'single-pass-evidence/single-pass-protocol.json','child-start.json','process.json','child.log'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def terminal(binding,expected):
    """Task identity precheck only; registered child terminal records come later."""
    assert binding['kind']=='teacher_single_pass_ClearML_supervised_Task_observation_v1'
    for key in ('task_id','worker_id','submission_script_SHA256','input_manifest_SHA256',
                'source_closure_SHA256','sequence_id','supervisor_SHA256'):
        assert binding[key]==expected[key]
    assert binding['actual_driver_SHA256']==DRIVER_SHA==expected['driver_SHA256']
    assert binding['container_image']==IMAGE==expected['container_image']
    assert binding['task_status']=='completed'
    assert binding['source_observation_independent_of_producer_report'] is True
    assert binding['physical_resource_admission_passed'] is True
    assert binding['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    assert binding['Docker_terminal_state_claimed'] is False
    assert binding['automatic_retry'] is False

def verify_saved(root,inventory,binding,expected):
    root=Path(root).absolute();terminal(binding,expected)
    assert not any(p.is_symlink() for p in (root,*root.parents))
    assert inventory['kind']=='teacher_single_pass_registered_small_outputs_v1'
    assert inventory['task_id']==expected['task_id'] and inventory['sequence_id']==expected['sequence_id']
    files=inventory['files'];names=[item['path'] for item in files]
    assert len(names)==len(set(names)) and REQUIRED<=set(names)
    for item in files:
        rel=Path(item['path']);assert not rel.is_absolute() and '..' not in rel.parts
        path=root/rel;assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
        assert type(item['bytes']) is int and item['bytes']>=0
        assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256']
        registered=item['registered_artifact']
        assert registered['task_id']==expected['task_id']
        assert registered['bytes']==item['bytes'] and registered['sha256']==item['sha256']
    path=Path(__file__).resolve().parent/'single_pass_supervised_process_contract.py'
    assert sha(path)==PROCESS_READER_SHA
    spec=importlib.util.spec_from_file_location('_pinned_supervised_process_fields',path)
    process_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(process_reader)
    read=lambda name:json.loads((root/name).read_bytes())
    process_expected=dict(expected,independent_observed_at=binding['observed_at'])
    process=process_reader.validate(read('child-start.json'),read('process.json'),process_expected)
    report=read('single-pass-independent-targets.json');execution=read('execution.json')
    assert report['kind']=='mixed_teacher_single_pass_independent_targets_v1'
    assert report['sequence_id']==execution['sequence']==expected['sequence_id']
    assert execution['protocol']=='mixed_teacher_single_pass_v1'
    assert execution['failure'] is None and execution['automatic_retry'] is False
    seconds=execution['wall_seconds']
    assert type(seconds) in (int,float) and math.isfinite(seconds)
    assert 0<=seconds<=process['supervisor_wall_seconds']
    assert report['actual_single_pass_driver_SHA256']==DRIVER_SHA
    assert report['manifest_sha256']==expected['input_manifest_SHA256']
    assert report['single_pass_source_closure_SHA256']==expected['source_closure_SHA256']
    assert sha(root/'source-lock.json')==expected['source_closure_SHA256']
    assert sha(root/'resource-admission.json')==report['resource_admission_SHA256']
    admission=read('resource-admission.json')
    assert admission['purpose']=='independent_teacher_single_pass_numeric'
    assert admission['resource_admission_passed'] is True and admission['container_image']==IMAGE
    assert admission['input_manifest_sha256']==expected['input_manifest_SHA256']
    assert admission['single_pass_source_closure_sha256']==expected['source_closure_SHA256']
    assert admission['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    for item in files:
        path=root/item['path'];assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256']
    return dict(kind='teacher_single_pass_ClearML_supervised_saved_transport_fields_v1',
        task_id=expected['task_id'],sequence_id=expected['sequence_id'],saved_files=len(files),
        process_observation=process,sequence_driver_wall_seconds=seconds,
        saved_bytes_SHA_rechecked=True,Docker_terminal_state_validated=False,
        live_registration_end_recheck_still_required=True,
        full_target_protocol_native_and_factor_checks_still_required=True,
        full_teacher_scientific_acceptance=False,original_five_scope_join_still_required=True,
        priority_training_admitted=False)
