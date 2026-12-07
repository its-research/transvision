"""Verify preserved actual native0087 qualification, not helper-only controls.

Linux byte/source receipt reader only. Expected receipt pins and actual launch
identity must come from the concrete external execution authorization/source lock.
This reader does not grant a full46 attempt, publication or live Task switch.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

PLAN='d8807e48a89142a26ef7c7b55a24bcc9136c018dc715f4a7baa0c40de8b4a487'
GRANT='b4ff96e8f84378bffc75c1e4dfaefc84fc89df2ba48d6b408e3e8936005e4a36'
CONTROLLER='4430837bd79c38e71b23c795e387336ce0e933d3b5d127a6a52425d1a973e604'
ENTRY='467d7bd135771987821c6e881c787a44f55375b12edd9c9f03f12ea41257d9c1'
READER='834631a764d801e6f26a1e5342aaaf0419d62d94a4428208184bdfe9101b2cc1'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
DRIVER='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
CLOSURE='42c1bd27f6166f472a641a0f28273c2c428455c602cd51bb8c4ecda5bebfe9c2'
PROCESS_READER='5784262a3615994dd05efb3f9c46776105d048a5854eeb54f127a5a564fd307a'
SCOPE='teacher3407_native_source_factor_full0087_entry_qualification_once'
REQUIRED={'qualification-start.json','qualification-terminal.json','native0087-readback.json',
          'attempt/child-start.json','attempt/process.json','attempt/child.log',
          'attempt/sequence-output/execution.json',
          'attempt/sequence-output/single-pass-independent-targets.json',
          'attempt/sequence-output/single-pass-evidence/candidate-report.json',
          'attempt/sequence-output/single-pass-evidence/single-pass-protocol.json',
          'attempt/sequence-output/single-pass-evidence/candidate-requests.bin',
          'attempt/sequence-output/single-pass-evidence/candidate-results.bin',
          'resource-admission.json','supervisor-exit.json','reader-exit.json'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def ordinary(root,name):
    relative=Path(name)
    assert type(name) is str and not relative.is_absolute() and '..' not in relative.parts
    path=root/relative
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    return path


def validate(root,expected):
    assert sys.platform=='linux' and not sys.flags.optimize
    root=Path(root).absolute()
    assert not any(p.is_symlink() for p in (root,*root.parents))
    for key,pin in [('qualification_plan_SHA256',PLAN),('qualification_grant_SHA256',GRANT),
                    ('qualification_controller_SHA256',CONTROLLER),('qualification_entry_SHA256',ENTRY),
                    ('qualification_reader_SHA256',READER)]:
        assert expected[key]==pin
    assert type(expected['CID']) is str and len(expected['CID'])==64
    assert all(c in '0123456789abcdef' for c in expected['CID'])
    read=lambda name:json.loads(ordinary(root,name).read_bytes())
    for name,key in [('complete-collection.json','complete_collection_SHA256'),
                     ('saved-files-SHA-readback-on112.json','saved_files_receipt_SHA256')]:
        assert digest(ordinary(root,name))==expected[key]
    complete=read('complete-collection.json');saved=read('saved-files-SHA-readback-on112.json')
    launch,state=complete['launch'],complete['state']
    assert launch['docker_exit']==0 and type(launch['docker_exit']) is int
    assert launch['CID']==expected['CID'] and launch['image']==IMAGE
    assert launch['actual_started_UTC']==state['StartedAt']==expected['actual_started_UTC']
    assert state['Status']=='exited' and state['Running'] is False
    assert type(state['ExitCode']) is int and state['ExitCode']==0
    assert state['OOMKilled'] is state['Dead'] is False
    assert complete['large_inputs_not_transferred_or_deleted'] is True
    assert complete['full46_teacher_accepted'] is False
    assert saved['all_saved_files_SHA_verified_on112'] is True
    files=saved['files'];names=[row['name'] for row in files]
    assert len(names)==len(set(names)) and REQUIRED<=set(names)
    assert 'failure.json' not in names
    assert sum(row['bytes'] for row in files)<=64*1024**2
    for row in files:
        assert type(row['bytes']) is int and 0<=row['bytes']<=32*1024**2
        path=ordinary(root,row['name'])
        assert path.stat().st_size==row['bytes'] and digest(path)==row['sha256']
    start,terminal=read('qualification-start.json'),read('qualification-terminal.json')
    assert start['scope']==terminal['scope']==SCOPE
    assert start['plan_SHA256']==PLAN and start['authorization_SHA256']==GRANT
    assert start['automatic_retry'] is terminal['automatic_retry'] is False
    assert type(terminal['numeric_exit']) is type(terminal['reader_exit']) is int
    assert terminal['numeric_exit']==terminal['reader_exit']==0 and terminal['failure'] is None
    assert terminal['full46_teacher_accepted'] is terminal['live_task_switch_authorized'] is False
    assert terminal['priority_training_admitted'] is terminal['formal_resource_comparison'] is False
    for name in ('supervisor-exit.json','reader-exit.json'):
        value=read(name);assert type(value['exit_code']) is int and value['exit_code']==0
        assert value['automatic_retry'] is False
    proof=read('native0087-readback.json')
    assert complete['qualification_proof']==proof
    assert proof['kind']=='single_pass_actual_native0087_driver_against_sealed_baseline_fields_v1'
    assert proof['events']==20 and proof['labels']==17307
    assert proof['complete_ordered_original_input_and_result_bytes_equal'] is True
    assert proof['original_complete_trajectory_result_equal_except_elapsed'] is True
    assert proof['semantic_ATOL_RTOL']==[1e-8,1e-8] and proof['factor_ATOL_RTOL']==[1e-4,1e-4]
    checked=proof['checked_source_native_factor_report']
    assert checked['sequence_id']=='0087' and checked['events']==20 and checked['labels']==17307
    assert checked['factor_rows']==442
    assert checked['database_sha256']=='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
    process_reader=Path(__file__).resolve().parent/'single_pass_supervised_process_contract.py'
    assert digest(process_reader)==PROCESS_READER
    spec=importlib.util.spec_from_file_location('preserved_native0087_process_fields',process_reader)
    process=importlib.util.module_from_spec(spec);spec.loader.exec_module(process)
    child_start=read('attempt/child-start.json')
    assert process.instant(state['StartedAt'])<=process.instant(child_start['spawn_requested_at'])
    process_fields=process.validate(child_start,read('attempt/process.json'),dict(
        sequence_id='0087',driver_SHA256=DRIVER,supervisor_SHA256=process.SUPERVISOR_SHA,
        python_executable='/usr/bin/python3.12',child_output_directory='/output/attempt/sequence-output',
        independent_observed_at=state['FinishedAt']))
    assert process_fields==proof['process_observation']
    execution=read('attempt/sequence-output/execution.json')
    assert execution['sequence']=='0087' and execution['failure'] is None and execution['automatic_retry'] is False
    seconds=execution['wall_seconds']
    assert type(seconds) in (int,float) and 0<=seconds<=process_fields['supervisor_wall_seconds']
    target='attempt/sequence-output/single-pass-independent-targets.json'
    assert digest(ordinary(root,target))==proof['target_report_SHA256']
    report=read(target)
    assert report['actual_single_pass_driver_SHA256']==DRIVER
    assert report['single_pass_source_closure_SHA256']==CLOSURE
    assert report['resource_admission_SHA256']==digest(ordinary(root,'resource-admission.json'))
    assert report['kind']=='mixed_teacher_single_pass_independent_targets_v1'
    prefix='attempt/sequence-output/single-pass-evidence/candidate-'
    for suffix,pin in [('requests.bin','f3630b73d17387f887b26e99e41f7c67797f9b7eac3313876c7a26b778187b8a'),
                       ('results.bin','5762ac28a74d07c14071dd1be68994298b32179f2fe215caf0f265deb221fe5e')]:
        path=ordinary(root,prefix+suffix)
        assert path.stat().st_size==553824 and digest(path)==pin
    for row in files:
        path=ordinary(root,row['name'])
        assert path.stat().st_size==row['bytes'] and digest(path)==row['sha256']
    for name,key in [('complete-collection.json','complete_collection_SHA256'),
                     ('saved-files-SHA-readback-on112.json','saved_files_receipt_SHA256')]:
        assert digest(ordinary(root,name))==expected[key]
    return dict(kind='preserved_actual_native0087_qualification_evidence_join_v1',
                actual_native0087_recorded_qualification_validated=True,
                launch_and_saved_receipt_pins=expected,events=20,labels=17307,factor_rows=442,
                source_controller_zero_restart_assertion_retained=True,
                numerical_oracles_reexecuted=False,new_execution_or_publication_authorized=False,
                live_task_switch_authorized=False,full46_teacher_accepted=False,
                priority_training_admitted=False,formal_resource_comparison=False)
