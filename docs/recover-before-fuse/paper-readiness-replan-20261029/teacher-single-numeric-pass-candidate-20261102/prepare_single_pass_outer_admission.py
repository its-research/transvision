"""Source-locked staged cohort admission, not a Task publisher or stop command.

Only an externally pinned, concrete new-cohort authorization can enter prepare.
Actual scientific execution remains in the separately locked cohort executor.
No execution, source publication, Task creation or mutation occurs on import.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

TASK='18abed2123c14d63ac411ec7ea6ba611'
WORKER='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
MANIFEST='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
CLOSURE='42c1bd27f6166f472a641a0f28273c2c428455c602cd51bb8c4ecda5bebfe9c2'
PINS={
 'read_preserved_native0087_admission.py':'46537a43445189fc24c2fd249f1d1dfedccfe496602b4fcd7039f61daba37526',
 'check_sealed_legacy_before_cohort.py':'e530d018621511ecf58dbf47a62d0fb0bdbc5364111cdcde390a03e46b41fc29',
 'check_staged_single_pass_inputs.py':'f6cb6c1cd08e295540f472272c0801cb176afa06e7b273f4e0775d46e4f05e87',
 'single_pass_whole_host_resource_contract.py':'c8b9ad10eb525404d5389c273898e1426a870dd81d2e9c63a16ea046d80bb2f6',
 'observe_single_pass_whole_host_resources.py':'9a813024f04fcbb201bf63b6d678435e3f1fb32f9d25b52f91040d0b50badaf3',
 'single_pass_cohort_executor.py':'491c2bf7044f6d92ad12b72856078a72cd6e54a66e8d1392911674677387b312'}

def digest(path):
    path=Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    before=path.stat();h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024**2),b''):h.update(block)
    after=path.stat()
    fields=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert fields(before)==fields(after)
    return h.hexdigest()

def validate_authority(grant):
    assert grant['scope']=='teacher3407_staged_single_pass_complete_cohort_once'
    assert grant['approved'] is True
    assert grant['maximum_attempts']==1 and type(grant['maximum_attempts']) is int
    assert grant['execution_authorized'] is grant['result_publication_authorized'] is True
    assert grant['automatic_retry'] is False
    assert grant['worker_id']==WORKER and grant['predecessor_task_id']==TASK
    assert type(grant['task_id']) is str and len(grant['task_id'])==32
    assert all(c in '0123456789abcdef' for c in grant['task_id']) and grant['task_id']!=TASK
    assert grant['parallel_sequences']==8 and type(grant['parallel_sequences']) is int
    assert grant['semantic_ATOL_RTOL']==[1e-8,1e-8] and grant['factor_ATOL_RTOL']==[1e-4,1e-4]
    assert grant['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    assert grant['manifest_SHA256']==MANIFEST and grant['driver_source_closure_SHA256']==CLOSURE
    assert grant['admission_dependency_sources']==PINS
    assert type(grant['runtime_unpacked_bytes']) is int and grant['runtime_unpacked_bytes']>0
    for key in ('admission_entry_SHA256','bootstrap_script_SHA256','source_package_SHA256'):
        assert type(grant[key]) is str and len(grant[key])==64
        assert all(c in '0123456789abcdef' for c in grant[key])
    authority=grant['resource_authority']
    assert authority['task_id']==grant['task_id'] and authority['worker_id']==WORKER
    for key in ('parallel_sequences','semantic_ATOL_RTOL','factor_ATOL_RTOL',
                'automatic_retry','new_CPU_RAM_thread_affinity_or_GPU_limits_added'):
        assert authority[key]==grant[key]
    assert authority['manifest_sha256']==MANIFEST and authority['source_closure_sha256']==CLOSURE

def modules():
    result={}
    for name,pin in PINS.items():
        path=Path(__file__).absolute().parent/name;assert digest(path)==pin
        spec=importlib.util.spec_from_file_location('_outer_'+path.stem,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result[name]=module
    return result

def current_task_source(task,grant):
    task.reload()
    assert task.id==grant['task_id'] and task.data.last_worker==WORKER
    assert getattr(task.status,'value',str(task.status))=='in_progress'
    destination=getattr(task,'output_uri',None)
    assert type(destination) is str
    assert destination=='http://10.100.34.118:8081' or destination.startswith('http://10.100.34.118:8081/')
    assert task.data.to_dict()['container']['image']==grant['resource_authority']['frozen_container_reference']
    script=task.data.script
    assert type(script.diff) is str and script.diff
    assert hashlib.sha256(script.diff.encode()).hexdigest()==grant['bootstrap_script_SHA256']

def verified_archive_inventory(settings,rows):
    """Cached status follows full current SHA, never file existence alone."""
    result=[]
    for row in rows:
        assert type(row['source_task']) is str and len(row['source_task'])==32
        assert all(c in '0123456789abcdef' for c in row['source_task'])
        assert Path(row['artifact']).name==row['artifact'] and row['artifact'] not in ('.','..')
        path=Path(settings['archive_root'])/row['source_task']/(row['artifact']+'.tar.gz')
        assert path.stat().st_size==row['archive_bytes'] and digest(path)==row['archive_sha256']
        result.append(dict(sequence_id=row['sequence_id'],path=str(path),
                           bytes=row['archive_bytes'],sha256=row['archive_sha256']))
    assert len(result)==len({r['sequence_id'] for r in result})
    return result

def prepare(settings,*,authorization,authorization_sha256,qualification_root,
            legacy_groups,legacy_checker,source_package,work_path,output):
    assert sys.platform=='linux' and not sys.flags.optimize
    assert digest(authorization)==authorization_sha256
    grant=json.loads(Path(authorization).read_bytes());validate_authority(grant)
    assert digest(__file__)==grant['admission_entry_SHA256']
    assert digest(source_package)==grant['source_package_SHA256']
    assert settings['manifest_sha256']==MANIFEST and settings['source_lock_sha256']==CLOSURE
    assert legacy_groups==grant['sealed_legacy_groups']
    loaded=modules()
    from clearml import Task
    task=Task.get_task(task_id=grant['task_id']);current_task_source(task,grant)
    predecessor=Task.get_task(task_id=TASK);predecessor.reload()
    assert getattr(predecessor.status,'value',str(predecessor.status)) in ('stopped','completed')
    # The original qualification reader verifies actual CID/start, all saved
    # bytes, ordered baseline streams, original native/factor/trajectory results.
    qualification=loaded['read_preserved_native0087_admission.py'].validate(
        qualification_root,grant['native0087_expected'])
    input_audit=loaded['check_staged_single_pass_inputs.py']
    assert digest(settings['manifest'])==MANIFEST
    data=json.loads(Path(settings['manifest']).read_bytes())
    rows=input_audit.pending_rows(data,settings['sealed_legacy_sequences'])
    assert [r['sequence_id'] for r in rows]==grant['pending_sequences']
    assert settings['sealed_legacy_sequences']==grant['sealed_sequences']
    resource=loaded['single_pass_whole_host_resource_contract.py']
    observer=loaded['observe_single_pass_whole_host_resources.py']
    authority=grant['resource_authority']
    # Refuse overlap before long reads, without pretending that unverified
    # archives are either cached or missing. Full predicates run below.
    pre_archive=observer.observe(task,work_path)
    assert pre_archive['active_GPU_compute_UUIDs']==[]
    assert pre_archive['proc_device_minor_UUIDs']==authority['expected_host_uuid_by_minor']
    assert {p['id'] for p in pre_archive['peer_workers']}==resource.PEERS
    for peer in pre_archive['peer_workers']:
        assert peer['task_id']==(grant['task_id'] if peer['id']==WORKER else None)
    verified_before=verified_archive_inventory(settings,rows)
    cached=[r['sequence_id'] for r in verified_before]
    initial_plan=resource.storage(rows,grant['runtime_unpacked_bytes'],cached)
    initial=observer.observe(task,work_path)
    resource.validate(initial,authority,initial_plan,manifest_sha256=MANIFEST,closure_sha256=CLOSURE,
        rows=rows,runtime_unpacked_bytes=grant['runtime_unpacked_bytes'],already_verified_archives=cached)
    output=Path(output).absolute();work_path=Path(work_path).absolute()
    assert output.is_relative_to(work_path) and output.parent.is_dir() and not output.exists()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    output.mkdir()
    def write(name,value):
        path=output/name
        with path.open('x') as handle:json.dump(value,handle,indent=2,allow_nan=False)
        return path
    write('admission-request.json',dict(authorization_SHA256=authorization_sha256,
        actual_native0087_preserved_qualification=qualification,
        initial_archives_full_SHA_verified=verified_before,automatic_retry=False))
    try:
        legacy=loaded['check_sealed_legacy_before_cohort.py'].verify(predecessor,legacy_groups,
            base_entry=settings['base_entry_root'],source_lock=settings['source_lock'],
            checker=legacy_checker,output=output/'legacy-recheck')
        assert set(legacy['sequences'])|{'0087'}==set(settings['sealed_legacy_sequences'])
        inputs=input_audit.audit(settings,output/'input-preflight')
        assert inputs['runtime_unpacked_bytes']==grant['runtime_unpacked_bytes']
        verified=[r['sequence_id'] for r in inputs['verified_archives']]
        assert verified==[r['sequence_id'] for r in rows]
        assert inputs['verified_archives']==verified_before
        final_plan=resource.storage(rows,inputs['runtime_unpacked_bytes'],verified)
        current_task_source(task,grant)
        final=observer.observe(task,work_path)
        admitted=resource.validate(final,authority,final_plan,
            manifest_sha256=MANIFEST,closure_sha256=CLOSURE,rows=rows,
            runtime_unpacked_bytes=inputs['runtime_unpacked_bytes'],already_verified_archives=verified)
        admission=write('resource-admission.json',admitted)
        final_settings=dict(settings,resource_admission=str(admission),
            resource_admission_sha256=digest(admission),attempt_root=str(output/'attempts'),
            outer_admission_and_execution_authority_verified=True)
        (output/'attempts').mkdir()
        assert digest(authorization)==authorization_sha256 and digest(source_package)==grant['source_package_SHA256']
        assert digest(__file__)==grant['admission_entry_SHA256']
        modules();current_task_source(task,grant)
        # Reapply the original age predicate after final source checking, before
        # issuing the receipt; a stale initial observation never opens dispatch.
        resource.validate(final,authority,final_plan,manifest_sha256=MANIFEST,closure_sha256=CLOSURE,
            rows=rows,runtime_unpacked_bytes=inputs['runtime_unpacked_bytes'],already_verified_archives=verified)
        result=dict(kind='teacher_single_pass_outer_admitted_cohort_v1',task_id=grant['task_id'],
            worker_id=WORKER,parallel_sequences=8,automatic_retry=False,
            semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
            new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
            concrete_execution_and_publication_authority_verified=True,
            actual_native0087_complete_qualification_verified=True,
            sealed_legacy_original30_and_saved_registration_SHA_verified=True,
            live_physical_and_resource_admission_verified=True,
            all_original_input_archives_runtime_references_verified=True,
            input_manifest_SHA256=MANIFEST,source_closure_SHA256=CLOSURE,
            resource_admission_SHA256=digest(admission),authorization_SHA256=authorization_sha256,
            pending_sequences=[r['sequence_id'] for r in rows],sealed_sequences=settings['sealed_legacy_sequences'],
            qualification=qualification,legacy=legacy,inputs=inputs,
            actual_numeric_or_model_execution=False,full_teacher_scientific_acceptance=False)
        receipt=write('outer-admission.json',result)
        write('cohort-settings.json',final_settings)
        return dict(settings=final_settings,rows=rows,external_receipt=str(receipt),
                    external_receipt_sha256=digest(receipt),actual_execution_started=False)
    except BaseException as error:
        write('failure.json',dict(failure_type=type(error).__name__,automatic_retry=False,
                                 partial_outputs_preserved=True,existing_tasks_modified=False))
        raise
