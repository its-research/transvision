"""Unqualified explicit-protocol driver. No execution or task action on import.

The old manifest and original source/native/factor functions remain unchanged.
They are admitted as reused dependencies, never represented as the new entrypoint.
Requires a new source-locked Linux admission and qualified outer orchestration.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import time
import traceback

BASE_SHA='e019b98fb2f3b07deef6754b94c3cd496b9e9be08b27b355fe8ac4af6cbfa085'
EXECUTOR_SHA='a23724ff2dad863b9097ae8c6578cf6132d0f7eb17a95896de90893e1eee7a24'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
NEW_SOURCES={'run_mixed_teacher_single_pass.py','single_pass_sequence_executor.py',
             'single_pass_report_contract.py','guarded_single_pass.py'}
REQUIRED_BASE={'run_mixed_teacher_numeric.py','validate_mixed_teacher_receipt.py',
               'validate_mixed_native_provenance.py','original-input-manifest.json',
               'candidate-input-manifest.json','prepare_mixed_numeric_manifest.py','join_mixed_teacher_numeric.py',
               'verification-entry.py','verification-reader.py','jumps_once.py','teacher_jumps_scope.py'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def source_lock(path,pin,base_root):
    assert sha(path)==pin
    value=json.loads(Path(path).read_bytes())
    assert value['kind']=='teacher_single_pass_explicit_source_closure_v1'
    assert value['original_base_driver_SHA256']==BASE_SHA
    assert set(value['new_sources'])==NEW_SOURCES
    assert value['new_sources']['single_pass_sequence_executor.py']==EXECUTOR_SHA
    assert REQUIRED_BASE<=set(value['base_files'])
    here=Path(__file__).resolve().parent
    for folder,key in ((here,'new_sources'),(Path(base_root),'base_files')):
        for name,digest in value[key].items():
            assert Path(name).name==name and not (folder/name).is_symlink()
            assert sha(folder/name)==digest
    assert value['base_files']['run_mixed_teacher_numeric.py']==BASE_SHA
    assert value['original_semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert value['original_factor_ATOL_RTOL']==[1e-4,1e-4]
    assert value['frozen_input_model_budget_unchanged'] is True
    assert value['legacy_reports_and_manifests_rewritten'] is False
    return value

def load_base(base_root):
    root=Path(base_root).resolve();path=root/'run_mixed_teacher_numeric.py'
    assert sha(path)==BASE_SHA
    for name in ('validate_mixed_teacher_receipt','validate_mixed_native_provenance'):
        if name in sys.modules:assert Path(sys.modules[name].__file__).resolve()==root/(name+'.py')
    sys.path.insert(0,str(root))
    spec=importlib.util.spec_from_file_location('_admitted_original_mixed_driver_dependency',path)
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    return base

def validate_admission(admission,input_pin,source_pin):
    assert admission['purpose']=='independent_teacher_single_pass_numeric'
    assert admission['resource_admission_passed'] is True
    assert admission['input_manifest_sha256']==input_pin
    assert admission['single_pass_source_closure_sha256']==source_pin
    assert admission['container_image']==IMAGE
    assert admission['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    assert set(admission['CPU_affinity'])==set(os.sched_getaffinity(0))
    assert type(admission['reserved_shared_disk_bytes']) is int and admission['reserved_shared_disk_bytes']>=0
    # Actual GPU UUID/overlap, resource floors and source of this admission must
    # be verified by the source-locked outer bootstrap and independent collector.

def main():
    ap=argparse.ArgumentParser()
    for name in ('manifest','source-lock','base-entry-root','runtime-package','reference-bundle','output','resource-admission'):
        ap.add_argument('--'+name,type=Path,required=True)
    for name in ('manifest-sha256','source-lock-sha256','resource-admission-sha256','sequence'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--archive-root',type=Path,required=True)
    a=ap.parse_args()
    assert platform.system()=='Linux' and not sys.flags.optimize
    closure=source_lock(a.source_lock,a.source_lock_sha256,a.base_entry_root)
    assert sha(a.resource_admission)==a.resource_admission_sha256
    admission=json.loads(a.resource_admission.read_bytes())
    validate_admission(admission,a.manifest_sha256,a.source_lock_sha256)
    base=load_base(a.base_entry_root)
    data=base.read_manifest(a.manifest,a.manifest_sha256)
    assert a.manifest.name in closure['base_files'] and closure['base_files'][a.manifest.name]==a.manifest_sha256
    assert a.manifest.resolve()==a.base_entry_root.resolve()/a.manifest.name
    rows=[r for r in data['rows'] if r['sequence_id']==a.sequence];assert len(rows)==1;row=rows[0]
    archive=a.archive_root/row['source_task']/(row['artifact']+'.tar.gz')
    assert archive.is_file() and archive.stat().st_size==row['archive_bytes'] and sha(archive)==row['archive_sha256']
    output=a.output.absolute();assert output.parent.exists() and not output.exists()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    assert shutil.disk_usage(output.parent).free>sum(r['bytes'] for r in row['storage']['members'])+admission['reserved_shared_disk_bytes']
    output.mkdir();started=time.monotonic();failure=None
    try:
        runtime=output/'runtime'
        expectation=base.stage_frozen_runtime(a.runtime_package,runtime,data['source_bindings'],row['source_task'])
        assert expectation==data['source_expectation_sha256_by_producer'][row['source_task']]
        entry=base.load_entry(runtime,expectation)
        selected=output/'sequence';entry.materialize_sequence(archive,row['storage'],selected)
        native_plan=json.loads((selected/'plan.json').read_bytes());native_receipt=json.loads((selected/'receipt.json').read_bytes())
        provenance=base.validate_native(native_plan,native_receipt,row['source_task'],data['published_plan'],data['source_bindings'])
        events=[e for e in data['events']['events'] if e['sequence_id']==a.sequence];assert events
        native=entry.verify_native_sequence(selected,row['storage'],data['published_plan'],events)
        factor_path=runtime/'portable_sequence_factors_candidate.py';assert sha(factor_path)==entry.FACTOR_ENTRY_SHA
        spec=importlib.util.spec_from_file_location('_single_pass_original_factors',factor_path)
        factors=importlib.util.module_from_spec(spec);spec.loader.exec_module(factors)
        from relocated_references import RelocatedReferences
        inventory=runtime/'target-reference-transport-inventory-20261021.json'
        assert sha(inventory)=='7a5b46c1e5acca6596423d8b9a7dab376dd86fb05f64e7c8eca7ad8bcde8b688'
        relocation=RelocatedReferences(a.reference_bundle,inventory,sha(inventory))
        references=factors.load_references(data['published_plan'],relocation=relocation)
        factors.verify_reference_files(references,data['published_plan'],relocation=relocation)
        dbrow=next(r for r in row['storage']['members'] if r['path'].endswith('.sqlite'));database=selected/dbrow['path']
        executor_path=Path(__file__).resolve().parent/'single_pass_sequence_executor.py';assert sha(executor_path)==EXECUTOR_SHA
        spec=importlib.util.spec_from_file_location('_explicit_single_pass_executor',executor_path)
        executor=importlib.util.module_from_spec(spec);spec.loader.exec_module(executor)
        target=executor.verify_targets(entry,database,dbrow,sequence=a.sequence,
            configuration=data['published_plan']['configuration'],events=events,
            expected_labels=row['serialized_counts']['labels'],output=output/'single-pass-evidence',
            progress=lambda value:print(json.dumps(dict(sequence=a.sequence,progress=value)),flush=True))
        factor_report=factors.verify_sequence(database,dbrow,sequence=a.sequence,references=references)
        factors.verify_reference_files(references,data['published_plan'],relocation=relocation)
        assert native['labels']==target['protocol_report']['labels']==row['serialized_counts']['labels']
        assert sha(a.manifest)==a.manifest_sha256 and sha(archive)==row['archive_sha256']
        assert sha(factor_path)==entry.FACTOR_ENTRY_SHA
        assert source_lock(a.source_lock,a.source_lock_sha256,a.base_entry_root)==closure
        result=dict(kind='mixed_teacher_single_pass_independent_targets_v1',sequence_id=a.sequence,
            source_task=row['source_task'],collection_task=base.NEW,rank=row['rank'],
            manifest_sha256=a.manifest_sha256,archive_sha256=row['archive_sha256'],
            source_provenance=provenance,native_streams=native,single_pass_targets=target,
            original_factors=factor_report,source_expectation_sha256=expectation,
            submitted_plan_sha256=hashlib.sha256(entry.canonical(data['published_plan'])).hexdigest(),
            original_base_driver_SHA256=BASE_SHA,actual_single_pass_driver_SHA256=sha(__file__),
            single_pass_source_closure_SHA256=a.source_lock_sha256,
            resource_admission_SHA256=a.resource_admission_sha256,
            original_frozen_entry_sha256=base.ORIGINAL_ENTRY_SHA,verification_entry_sha256=base.ENTRY_SHA,
            verification_reader_sha256=base.READER_SHA,factor_entry_sha256=entry.FACTOR_ENTRY_SHA,
            legacy_driver_entrypoint_executed=False,legacy_report_headers_rewritten=False,
            full46_teacher_accepted=False,priority_training_admitted=False,scientific_acceptance=False)
        with (output/'single-pass-independent-targets.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    except BaseException:
        failure=traceback.format_exc();raise
    finally:
        with (output/'execution.json').open('x') as f:json.dump(dict(sequence=a.sequence,source_task=row['source_task'],
            wall_seconds=time.monotonic()-started,failure=failure,automatic_retry=False,
            protocol='mixed_teacher_single_pass_v1',full46_teacher_accepted=False),f,indent=2)

if __name__=='__main__':main()
