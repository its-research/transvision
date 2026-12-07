"""Connect admitted whole-sequence operations to synchronous publication.

This is a dispatch component, not the outer authorization/resource/source gate.
It neither creates Tasks nor stops predecessors. The outer bootstrap must bind
the admission receipt to actual qualification, legacy preservation and resources.
No numerical or network work occurs on import.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

PINS={
 'single_pass_supervised_operation.py':'86b41446d6330eb5c1ee70d7ae31d4f9006c8ab52b698ab9aedc7fc04271d542',
 'eight_sequence_scheduler.py':'33bc37e7104f110a843aa786b8b349398189b8368c1ad57c6aa822728b74bc7f',
 'publish_single_pass_sequence_outputs.py':'d3a9304f0ca3e5b7698976ac080d58b159610f5d12e5cd14c71f341e5a2317d5'}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def ordinary(path):
    path=Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    return path

def modules():
    result={}
    for name,pin in PINS.items():
        path=ordinary(Path(__file__).absolute().parent/name)
        assert digest(path)==pin
        spec=importlib.util.spec_from_file_location('_cohort_'+path.stem,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result[name]=module
    return result

def compose(row,settings,task,publication_expected,operation,publisher):
    """A worker slot remains occupied until upload and registration checks finish."""
    result=operation.execute(settings,row)
    assert result['sequence_id']==row['sequence_id']
    assert result['actual_upload_performed'] is False
    registered=publisher.publish(task,result['inventory'],publication_expected,result['attempt'])
    assert registered['sequence_id']==row['sequence_id']
    assert registered['task_id']==publication_expected['task_id']
    assert registered['registered_metadata_matches_original_bytes'] is True
    assert registered['independent_download_and_saved_SHA_required'] is True
    return dict(sequence_id=row['sequence_id'],operation=result,publication=registered,
                independent_terminal_collection_still_required=True,
                full_teacher_scientific_acceptance=False)

def run_admitted(task,settings,rows,*,external_receipt,external_receipt_sha256):
    assert sys.platform=='linux' and not sys.flags.optimize
    receipt_path=ordinary(external_receipt)
    assert digest(receipt_path)==external_receipt_sha256
    admitted=json.loads(receipt_path.read_bytes())
    assert admitted['kind']=='teacher_single_pass_outer_admitted_cohort_v1'
    # These are source-bound preconditions established by the separate outer
    # gate, never inferred from producer success or granted by this component.
    for key in ('concrete_execution_and_publication_authority_verified',
                'actual_native0087_complete_qualification_verified',
                'sealed_legacy_original30_and_saved_registration_SHA_verified',
                'live_physical_and_resource_admission_verified',
                'all_original_input_archives_runtime_references_verified'):
        assert admitted[key] is True
    assert admitted['parallel_sequences']==8 and type(admitted['parallel_sequences']) is int
    assert admitted['automatic_retry'] is False
    assert admitted['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    assert admitted['semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert admitted['factor_ATOL_RTOL']==[1e-4,1e-4]
    assert admitted['input_manifest_SHA256']==settings['manifest_sha256']
    assert admitted['source_closure_SHA256']==settings['source_lock_sha256']
    assert admitted['resource_admission_SHA256']==settings['resource_admission_sha256']
    assert digest(ordinary(settings['manifest']))==settings['manifest_sha256']
    manifest=json.loads(Path(settings['manifest']).read_bytes())
    all_rows={r['sequence_id']:r for r in manifest['rows']};assert len(all_rows)==46
    ids=[r['sequence_id'] for r in rows];sealed=settings['sealed_legacy_sequences']
    assert 0<len(ids)<=45 and len(ids)==len(set(ids))
    assert len(sealed)==len(set(sealed)) and '0087' in sealed
    assert set(ids).isdisjoint(sealed) and set(ids)|set(sealed)==set(all_rows)
    assert admitted['pending_sequences']==ids and admitted['sealed_sequences']==sealed
    assert all(all_rows[r['sequence_id']]==r for r in rows), 'original row/rank changed'
    assert digest(ordinary(settings['resource_admission']))==settings['resource_admission_sha256']
    assert digest(ordinary(settings['source_lock']))==settings['source_lock_sha256']
    assert settings['outer_admission_and_execution_authority_verified'] is True
    loaded=modules()
    operation=loaded['single_pass_supervised_operation.py']
    publisher=loaded['publish_single_pass_sequence_outputs.py']
    scheduler=loaded['eight_sequence_scheduler.py']
    expected=dict(task_id=admitted['task_id'],worker_id=admitted['worker_id'],
                  concrete_outer_publication_authority_verified=True)
    publisher.identity(task,expected)
    root=Path(settings['attempt_root']).absolute()
    assert root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
    assert not (root/'cohort-result.json').exists()
    with (root/'cohort-request.json').open('x') as handle:
        json.dump(dict(external_receipt_SHA256=external_receipt_sha256,
                       pending_sequences=ids,parallel_sequences=8,automatic_retry=False),handle)
    result=scheduler.run_dynamic(rows,8,lambda row:compose(row,settings,task,expected,operation,publisher))
    result.update(kind='teacher_single_pass_admitted_cohort_dispatch_result_v1',
        external_receipt_SHA256=external_receipt_sha256,
        external_admission_provenance_not_established_by_this_component=True,
        new_resource_limits_added=False,whole_Task_completed=False,
        independent_terminal_download_and_full46_join_still_required=True,
        full_teacher_scientific_acceptance=False)
    with (root/'cohort-result.json').open('x') as handle:json.dump(result,handle,indent=2)
    assert digest(receipt_path)==external_receipt_sha256
    assert not result['failures'] and not result['unlaunched'], 'preserve failures; no retry'
    assert {r['sequence_id'] for r in result['results']}==set(ids)
    return result
