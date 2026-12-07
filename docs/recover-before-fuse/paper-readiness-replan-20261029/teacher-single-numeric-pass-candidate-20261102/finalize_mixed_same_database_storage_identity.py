"""Finalize fresh original-storage identity around the mixed full46 report join.

All byte checks run on Linux. Metadata must be independently observed on the
original storage by the outer controller, never synthesized as placeholder files.
No numerical calls and no teacher/priority/execution admission.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,math,sys

METADATA='d6e0f1ce14e9469577174b62fd85da94f3cdb157691bf6a9d261de514f2b28bf'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed(path,pin):
    path=Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    assert sha(path)==pin
    return path


def validate(proof,before,after,metadata,expected_before_sha):
    assert proof['kind']=='mixed_teacher_full46_original_five_same_database_fields_join_v1'
    assert proof['metadata_transport_source_SHA256']==METADATA
    assert proof['database_metadata_before_SHA256']==expected_before_sha
    assert proof['all46_target_and_original_five_same_database_fields_joined'] is True
    assert proof['original_five_source_aware_reader_retained'] is True
    assert proof['original_legacy30_checks_executed_in_fresh_children'] is True
    assert proof['original_storage_metadata_finalization_required'] is True
    assert proof['fresh_before_after_original_storage_stability_checked'] is False
    assert proof['database_payloads_provided_by_this_transport'] is proof['database_payload_SHA_rechecked'] is False
    assert proof['numerical_oracles_reexecuted'] is proof['report_headers_rewritten'] is False
    assert proof['task_execution_and_terminal_transport_still_required'] is True
    assert proof['full_teacher_scientific_acceptance'] is proof['priority_training_admitted'] is False
    coverage=proof['coverage']
    assert {key:coverage[key] for key in ('sequences','events','labels','factor_rows')}==dict(
        sequences=46,events=7445,labels=5560061,factor_rows=223355)
    rows=proof['sequences'];assert len(rows)==len({row['sequence_id'] for row in rows})==46
    expected={row['sequence_id'] for row in rows}
    for observation in (before,after):
        assert len(observation['files'])==46 and {row['sequence'] for row in observation['files']}==expected
    counts=proof['original_metadata_predicate_counts']
    assert counts['original_database_stat_calls']>=90 and counts['original_database_payload_reads']==0
    times=[]
    for value in (before['at'],after['at']):
        instant=datetime.datetime.fromisoformat(value)
        assert instant.tzinfo is not None;times.append(instant.timestamp())
    start,end=proof['report_started_epoch'],proof['report_finished_epoch']
    assert all(type(value) in (int,float) and math.isfinite(value) for value in (start,end))
    assert times[0]<=start<=end<=times[1]
    assert metadata.compare_before_after(before,after) is True
    return dict(kind='mixed_full46_same_database_original_storage_stability_finalization_v1',
        sequence_count=46,coverage=coverage,fresh_before_after_original_storage_identity_stable=True,
        actual_metadata_predicate_counts=counts,original_source_functions_modified=False,
        database_payload_available_or_new_SHA_claimed=False,numerical_oracles_reexecuted=False,
        actual_execution_and_saved_transport_binding_still_required=True,
        full_teacher_scientific_acceptance=False,priority_training_admitted=False,full_A_K_complete=False)


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    ap=argparse.ArgumentParser()
    for name in ('join-report','join-entry','before','after','metadata-reader'):
        ap.add_argument('--'+name,type=Path,required=True)
        ap.add_argument('--'+name+'-sha256',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    assert a.metadata_reader_sha256==METADATA
    inputs={name:fixed(getattr(a,name),getattr(a,name+'_sha256'))
            for name in ('join_report','join_entry','before','after','metadata_reader')}
    spec=importlib.util.spec_from_file_location('unchanged_original_storage_metadata_transport',inputs['metadata_reader'])
    metadata=importlib.util.module_from_spec(spec);spec.loader.exec_module(metadata)
    read=lambda name:json.loads(inputs[name].read_bytes())
    proof=read('join_report');assert proof['entry_SHA256']==a.join_entry_sha256
    result=validate(proof,read('before'),read('after'),metadata,a.before_sha256)
    for path,pin in proof['input_pins'].items():fixed(path,pin)
    ref=proof['target_field_proof'];fixed(ref['path'],ref['sha256'])
    for name,path in inputs.items():fixed(path,getattr(a,name+'_sha256'))
    out=a.output.absolute();assert not out.exists() and out.parent.is_dir()
    assert not any(path.is_symlink() for path in (out,*out.parents))
    result.update(entry_SHA256=sha(__file__),source_pins={name:dict(path=str(path),sha256=getattr(a,name+'_sha256'))
                  for name,path in inputs.items()})
    with out.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)
    print(json.dumps(dict(sequence_count=46,full_teacher_scientific_acceptance=False,
                          actual_execution_and_saved_transport_binding_still_required=True)))


if __name__=='__main__':main()
