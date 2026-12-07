"""Linux-only report-field collector component, not scientific acceptance.

Task/container/source/physical-resource and terminal transport proofs must be
validated by the separate independent collector. No Task mutation or numerics.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import platform
import sys
import traceback

CORE_SHA='841db036be24bf95dcaafb7207e793eebd1e752fa47f1b54c32067a778f514e3'
DRIVER_SHA='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
PROTOCOL_READER_SHA='9f5b5c92a074c471a497f781bc3acfcceff8f0274ea22799d2b55f426ba5d491'
LEGACY_CHECKER_SHA='2136b194def7c3d370b87fcea933bd349888ff7e443d8002ed2202674cd08e26'
FILES={'join_mixed_single_pass_reports.py','mixed_single_pass_cohort_reader.py','run_mixed_teacher_single_pass.py',
       'single_pass_sequence_executor.py','single_pass_report_contract.py','guarded_single_pass.py'}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path,pin):
    path=Path(path).absolute()
    assert not any(p.is_symlink() for p in (path,*path.parents))
    assert sha(path)==pin
    return json.loads(path.read_bytes())

def reader_sources(path,pin):
    value=read(path,pin)
    assert value['kind']=='teacher_single_pass_independent_reader_sources_v1'
    assert set(value['source_files'])==FILES
    assert value['source_files']['mixed_single_pass_cohort_reader.py']==CORE_SHA
    assert value['source_files']['run_mixed_teacher_single_pass.py']==DRIVER_SHA
    assert value['source_files']['single_pass_report_contract.py']==PROTOCOL_READER_SHA
    assert value['legacy_source_checker_SHA256']==LEGACY_CHECKER_SHA
    root=Path(__file__).resolve().parent
    for name,digest in value['source_files'].items():assert sha(root/name)==digest
    return value

def load(name,filename,pin):
    path=Path(__file__).resolve().parent/filename;assert sha(path)==pin
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

def main():
    ap=argparse.ArgumentParser()
    for name in ('manifest','source-lock','reader-sources','report-index','partition','base-entry-root',
                 'report-root','legacy-checker','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    for name in ('manifest-sha256','source-lock-sha256','reader-sources-sha256','report-index-sha256','partition-sha256'):
        ap.add_argument('--'+name,required=True)
    a=ap.parse_args()
    assert platform.system()=='Linux' and not sys.flags.optimize
    sources=reader_sources(a.reader_sources,a.reader_sources_sha256)
    core=load('_explicit_mixed_cohort_field_reader','mixed_single_pass_cohort_reader.py',CORE_SHA)
    driver=load('_explicit_mixed_driver_source_contract','run_mixed_teacher_single_pass.py',DRIVER_SHA)
    protocol=load('_explicit_single_pass_field_contract','single_pass_report_contract.py',PROTOCOL_READER_SHA)
    assert a.manifest_sha256==core.MANIFEST_SHA
    closure=driver.source_lock(a.source_lock,a.source_lock_sha256,a.base_entry_root)
    base=driver.load_base(a.base_entry_root)
    data=base.read_manifest(a.manifest,a.manifest_sha256)
    assert a.manifest.resolve()==a.base_entry_root.resolve()/'candidate-input-manifest.json'
    index=read(a.report_index,a.report_index_sha256)
    assert index['kind']=='mixed_teacher_single_pass_report_index_v1'
    assert index['report_headers_rewritten'] is False
    assert index['full_teacher_scientific_acceptance'] is False
    parts=read(a.partition,a.partition_sha256)
    assert parts['kind']=='teacher_single_pass_sealed_report_partition_v1'
    assert parts['input_manifest_sha256']==a.manifest_sha256
    assert parts['report_index_sha256']==a.report_index_sha256
    assert parts['same_once_execution_slots_not_added'] is True
    assert sha(a.legacy_checker)==LEGACY_CHECKER_SHA
    output=a.output.absolute();assert not output.exists() and output.parent.is_dir()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    output.mkdir()
    try:
        result=core.join_records(index['reports'],data,a.manifest_sha256,closure,a.source_lock_sha256,
            parts['protocol_sequences'],a.report_root,output/'source-check-work',a.legacy_checker,protocol,
            manifest_path=a.manifest,closure_path=a.source_lock)
        for path,pin in ((a.manifest,a.manifest_sha256),(a.source_lock,a.source_lock_sha256),
                         (a.reader_sources,a.reader_sources_sha256),(a.report_index,a.report_index_sha256),
                         (a.partition,a.partition_sha256)):
            assert sha(path)==pin
        assert reader_sources(a.reader_sources,a.reader_sources_sha256)==sources
        result.update(at=datetime.datetime.now().astimezone().isoformat(),
            manifest_SHA256=a.manifest_sha256,source_closure_SHA256=a.source_lock_sha256,
            independent_reader_sources_SHA256=a.reader_sources_sha256,report_index_SHA256=a.report_index_sha256,
            protocol_partition_SHA256=a.partition_sha256,actual_reader_entry_SHA256=sha(__file__),
            task_execution_and_transport_binding_validated=False,
            full_five_scope_same_database_bridge_executed=False,
            all_provided_input_and_reader_SHA_rechecked=True)
        with (output/'cohort-fields-join.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
        print(json.dumps(dict(output=str(output),coverage=result['coverage'],
            terminal_transport_and_original_five_scope_same_database_join_still_required=True,
            full_teacher_scientific_acceptance=False,priority_training_admitted=False)))
    except BaseException:
        with (output/'failure.json').open('x') as f:json.dump(dict(traceback=traceback.format_exc(),
            automatic_retry=False,partial_outputs_preserved=True,scientific_acceptance=False),f)
        raise

if __name__=='__main__':main()
