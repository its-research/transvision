"""Explicit mixed-format report reader, not a terminal transport/science gate.

Legacy report families keep their unchanged30-assertion reader in a fresh process.
New reports have a distinct protocol. No legacy numeric report is synthesized.
Completed-task transport, actual runtime admission and the original five-scope
same-database join remain mandatory outside this component.
"""
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys

LEGACY_CHECKER_SHA='2136b194def7c3d370b87fcea933bd349888ff7e443d8002ed2202674cd08e26'
DRIVER_SHA='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
BASE_SHA='e019b98fb2f3b07deef6754b94c3cd496b9e9be08b27b355fe8ac4af6cbfa085'
EXECUTOR_SHA='a23724ff2dad863b9097ae8c6578cf6132d0f7eb17a95896de90893e1eee7a24'
READER_SHA='9f5b5c92a074c471a497f781bc3acfcceff8f0274ea22799d2b55f426ba5d491'
HELPER_SHA='844490bf54edf7e4ff84f47d505cf1c38086802a670a8c76095637bf5dfc84ac'
FACTOR_ENTRY_SHA='4d404714c00911f8c9e230562d32073d4a4b9dc9d44aec5fff2f1e6cbb3d4892'
FACTOR_SHA='e80e39200dc67dbb836cd0ac78a4dfd580b1cea7ded514889f9397a2f465e9cc'
ENTRY_SHA='a92fcc7876a8b304b61f3fb0520a2d0bdca58c67fde3409b5c3ad0c874de9f9a'
ORIGINAL_ENTRY_SHA='09fe0ce2964b578cc502161ad6e06ed1a12a1295e69ebd9c6e953cec4bf7c362'
VERIFICATION_READER_SHA='42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'
PROTOCOLS={'restored112_payload_cache','3090_jumps_once','single_numeric_pass_v1'}
MANIFEST_SHA='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def integer(value):assert type(value) is int and value>=0;return value
def finite(value):assert type(value) in (int,float) and math.isfinite(value) and value>=0
def digest(value):assert type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value);return value

def ordinary(path,root):
    root=Path(root).absolute();path=Path(path)
    if not path.is_absolute():
        assert '..' not in path.parts;path=root/path
    path=path.absolute();assert path.is_relative_to(root)
    assert not any(p.is_symlink() for p in (path,*path.parents))
    return path

def read_artifact(record,root):
    path=ordinary(record['path'],root);body=path.read_bytes()
    assert hashlib.sha256(body).hexdigest()==digest(record['sha256'])
    if 'bytes' in record:assert integer(record['bytes'])==len(body)
    return body

def validate_closure(closure):
    assert closure['kind']=='teacher_single_pass_explicit_source_closure_v1'
    assert closure['original_base_driver_SHA256']==BASE_SHA
    assert closure['new_sources']=={'run_mixed_teacher_single_pass.py':DRIVER_SHA,
        'single_pass_sequence_executor.py':EXECUTOR_SHA,'single_pass_report_contract.py':READER_SHA,
        'guarded_single_pass.py':HELPER_SHA}
    assert closure['base_files']['run_mixed_teacher_numeric.py']==BASE_SHA
    assert closure['base_files']['candidate-input-manifest.json']==MANIFEST_SHA
    assert closure['original_semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert closure['original_factor_ATOL_RTOL']==[1e-4,1e-4]
    assert closure['frozen_input_model_budget_unchanged'] is True
    assert closure['legacy_reports_and_manifests_rewritten'] is False

def expected_rows(data):
    rows={r['sequence_id']:r for r in data['rows']};assert len(rows)==len(data['rows'])==46
    events={sid:[] for sid in rows}
    for event in data['events']['events']:events[event['sequence_id']].append(event)
    assert sum(map(len,events.values()))==7445
    factors={r['sequence_id']:r['factor_parity']['expected_rows'] for rank in data['receipt']['ranks'] for r in rank['sequences']}
    assert set(factors)==set(rows) and sum(factors.values())==223355
    assert sum(integer(r['serialized_counts']['labels']) for r in rows.values())==5560061
    return rows,events,factors

def validate_new(report,record,row,data,manifest_sha,closure,closure_sha,root,protocol_reader):
    assert manifest_sha==MANIFEST_SHA
    validate_closure(closure)
    assert sha(protocol_reader.__file__)==READER_SHA
    sid=row['sequence_id'];events=[e for e in data['events']['events'] if e['sequence_id']==sid]
    _,_,factor_rows=expected_rows(data)
    assert report['kind']=='mixed_teacher_single_pass_independent_targets_v1'
    assert report['sequence_id']==record['sequence_id']==sid
    assert report['source_task']==row['source_task'] and report['collection_task']==data['collection_task']
    assert report['rank']==row['rank']==sorted(r['sequence_id'] for r in data['rows']).index(sid)%4
    assert report['manifest_sha256']==manifest_sha and report['archive_sha256']==row['archive_sha256']
    assert report['original_base_driver_SHA256']==BASE_SHA==closure['base_files']['run_mixed_teacher_numeric.py']
    assert report['actual_single_pass_driver_SHA256']==DRIVER_SHA==closure['new_sources']['run_mixed_teacher_single_pass.py']
    assert report['single_pass_source_closure_SHA256']==closure_sha
    digest(report['resource_admission_SHA256'])  # Integrity/provenance requires the independent transport collector.
    assert report['legacy_driver_entrypoint_executed'] is False and report['legacy_report_headers_rewritten'] is False
    for key in ('full46_teacher_accepted','priority_training_admitted','scientific_acceptance'):assert report[key] is False
    assert report['original_frozen_entry_sha256']==ORIGINAL_ENTRY_SHA
    assert report['verification_entry_sha256']==ENTRY_SHA and report['verification_reader_sha256']==VERIFICATION_READER_SHA
    plan_sha=hashlib.sha256(canonical(data['published_plan'])).hexdigest()
    assert report['submitted_plan_sha256']==plan_sha
    source=row['source_task'];expectation=data['source_expectation_sha256_by_producer'][source]
    provenance=report['source_provenance']
    assert provenance['source_task']==source and provenance['exact_source_model_cache_protocol_binding'] is True
    assert provenance['runtime_source_files']==len(data['source_bindings']['expected_runtime_sources_by_producer'][source])
    assert report['source_expectation_sha256']==expectation
    database=next(r for r in row['storage']['members'] if r['path'].endswith('.sqlite'))['sha256']
    target=report['single_pass_targets']
    assert target['kind']=='teacher_single_pass_sequence_target_protocol_v1' and target['sequence_id']==sid
    assert target['database_identity']==dict(database_sha256=database,sequence_id=sid,events=len(events))
    assert target['single_pass_source_SHA256']==HELPER_SHA==closure['new_sources']['guarded_single_pass.py']
    assert target['reader_source_SHA256']==READER_SHA==closure['new_sources']['single_pass_report_contract.py']
    assert target['sequence_executor_source_SHA256']==EXECUTOR_SHA==closure['new_sources']['single_pass_sequence_executor.py']
    assert target['original_frozen_entry_SHA256']==ENTRY_SHA
    for key in ('native_source_and_model_provenance_still_required','original_factor_parity_still_required','source_and_full46_six_scope_join_still_required'):assert target[key] is True
    for key in ('scientific_acceptance','priority_training_admitted','full46_teacher_accepted','active_task_switch_authorized'):assert target[key] is False
    evidence=record['evidence'];assert set(evidence)=={'candidate_report','requests','results'}
    candidate=json.loads(read_artifact(evidence['candidate_report'],root))
    assert canonical(candidate)==canonical(target['protocol_report'])
    checked=protocol_reader.validate(candidate,dict(events=len(events),labels=row['serialized_counts']['labels'],database_sha256=database),
        read_artifact(evidence['requests'],root),read_artifact(evidence['results'],root))
    assert checked==target['protocol_field_and_stream_readback']
    native=report['native_streams']
    assert native['all_original_streams_and_commit_chains_verified'] is True
    assert native['sequence_id']==sid and native['events']==len(events)
    assert native['labels']==candidate['labels']==row['serialized_counts']['labels']
    assert native['database_sha256']==database and native['runtime_source_expectation_sha256']==expectation
    factor=report['original_factors'];assert report['factor_entry_sha256']==FACTOR_ENTRY_SHA
    assert factor['factor_oracle_sha256']==FACTOR_SHA and factor['sequence_id']==sid
    assert factor['database_sha256']==database and factor['atol']==factor['rtol']==1e-4
    finite(factor['max_abs_error']);assert integer(factor['rows'])==factor_rows[sid]
    binding=factor['reference_binding'];plan=data['published_plan']
    assert binding['checkpoint_sha256']==plan['checkpoint']['sha256']
    assert binding['final_model_sha256']==plan['final_refit_model_sha256']
    assert binding['numeric_reference_admission_sha256']==plan['numeric_reference_admission_sha256']
    assert binding['submitted_plan_sha256']==plan_sha
    assert binding['per_sequence_rows']==factor_rows and binding['reference_rows']==223355
    return dict(sequence_id=sid,protocol='single_numeric_pass_v1',events=len(events),labels=candidate['labels'],
        factor_rows=factor['rows'],source_task=source,database_sha256=database,common_factor_reference=binding)

def validate_coverage(metrics,data,partition):
    rows,events,factors=expected_rows(data)
    assert set(partition)==PROTOCOLS
    for ids in partition.values():assert type(ids) is list and len(ids)==len(set(ids))
    assert partition['restored112_payload_cache']==['0087']
    planned=[sid for ids in partition.values() for sid in ids]
    assert len(planned)==len(set(planned))==46 and set(planned)==set(rows)
    assert len(metrics)==46 and len({r['sequence_id'] for r in metrics})==46
    seen=set();source_counts={data['old_source_task']:0,data['collection_task']:0}
    reference=None
    for r in metrics:
        sid=r['sequence_id'];assert sid in rows and sid not in seen;seen.add(sid)
        assert r['protocol'] in PROTOCOLS and sid in partition[r['protocol']]
        assert integer(r['events'])==len(events[sid])==rows[sid]['serialized_counts']['events']
        assert integer(r['labels'])==rows[sid]['serialized_counts']['labels']
        assert integer(r['factor_rows'])==factors[sid]
        assert r['source_task']==rows[sid]['source_task'];source_counts[r['source_task']]+=1
        database=next(x for x in rows[sid]['storage']['members'] if x['path'].endswith('.sqlite'))['sha256']
        assert r['database_sha256']==database
        if reference is None:reference=r['common_factor_reference']
        assert r['common_factor_reference']==reference
    assert seen==set(rows) and source_counts=={data['old_source_task']:11,data['collection_task']:35}
    assert sum(r['events'] for r in metrics)==7445 and sum(r['labels'] for r in metrics)==5560061
    assert sum(r['factor_rows'] for r in metrics)==223355
    return dict(sequences=46,events=7445,labels=5560061,factor_rows=223355,production_source_counts=source_counts,
        verifier_protocol_counts={k:len(v) for k,v in partition.items()})

def join_records(records,data,manifest_sha,closure,closure_sha,partition,root,work,legacy_checker,protocol_reader,*,manifest_path,closure_path):
    """Run old family checks in fresh children; new reports use their own reader.

    This is deliberately not a transport or completed-task verification. Passing
    synthetic records here can never constitute scientific/runtime qualification.
    """
    assert not sys.flags.optimize and len(records)==46
    assert manifest_sha==MANIFEST_SHA and sha(manifest_path)==manifest_sha
    assert json.loads(Path(manifest_path).read_bytes())==data
    validate_closure(closure)
    assert sha(closure_path)==closure_sha and json.loads(Path(closure_path).read_bytes())==closure
    assert sha(protocol_reader.__file__)==READER_SHA
    rows,_,_=expected_rows(data)
    assert sorted(r['sequence_id'] for r in records)==sorted(rows)
    assert len({str(ordinary(r['path'],root)) for r in records})==46
    assert sha(legacy_checker)==LEGACY_CHECKER_SHA
    work=Path(work);assert not work.exists();work.mkdir()
    loaded={r['sequence_id']:json.loads(read_artifact(r,root)) for r in records}
    proofs={};metrics=[]
    for protocol in ('restored112_payload_cache','3090_jumps_once'):
        group=[r for r in records if r['protocol']==protocol]
        if not group:
            assert not partition[protocol];continue
        descriptor=[dict(sequence_id=r['sequence_id'],path=str(ordinary(r['path'],root)),sha256=r['sha256']) for r in group]
        path=work/(protocol+'-records.json');path.write_text(json.dumps(descriptor,indent=2)+'\n')
        output=work/(protocol+'-source-check.json')
        run=subprocess.run([sys.executable,'-B',str(legacy_checker),'--protocol',protocol,'--records',str(path),
            '--records-sha256',sha(path),'--output',str(output)],capture_output=True,text=True)
        (work/(protocol+'-execution.json')).write_text(json.dumps(dict(exit=run.returncode,stderr=run.stderr),indent=2)+'\n')
        assert run.returncode==0,run.stderr
        proof=json.loads(output.read_bytes())
        assert proof['protocol']==protocol and proof['all_original_per_report_assertions_preserved']==30
        assert proof['source_manifest_validated'] is True and proof['report_headers_rewritten'] is False
        assert proof['records_sha256']==sha(path)
        family_manifest=Path(proof['source_path'])/'candidate-input-manifest.json'
        assert sha(family_manifest)==proof['manifest_sha256']
        old_data=json.loads(family_manifest.read_bytes())
        strip=lambda d:{k:v for k,v in d.items() if k not in ('verification_source_chain','driver_pins')}
        assert canonical(strip(old_data))==canonical(strip(data))
        assert sorted(proof['subset']['sequences'])==sorted(r['sequence_id'] for r in group)
        for record in group:
            r=loaded[record['sequence_id']]
            metrics.append(dict(sequence_id=r['sequence_id'],protocol=protocol,events=r['events'],labels=r['numeric']['labels'],
                factor_rows=r['original_factors']['rows'],source_task=r['source_task'],database_sha256=r['database_sha256'],
                common_factor_reference=r['original_factors']['reference_binding']))
        proofs[protocol]=dict(path=str(output),sha256=sha(output))
    for record in records:
        assert record['protocol'] in PROTOCOLS
        if record['protocol']=='single_numeric_pass_v1':
            metrics.append(validate_new(loaded[record['sequence_id']],record,rows[record['sequence_id']],data,
                manifest_sha,closure,closure_sha,root,protocol_reader))
    coverage=validate_coverage(metrics,data,partition)
    assert sha(manifest_path)==manifest_sha and sha(closure_path)==closure_sha
    assert sha(legacy_checker)==LEGACY_CHECKER_SHA and sha(protocol_reader.__file__)==READER_SHA
    for record in records:
        read_artifact(record,root)
        if record['protocol']=='single_numeric_pass_v1':
            for item in record['evidence'].values():read_artifact(item,root)
    return dict(kind='mixed_teacher_new_protocol_cohort_fields_join_v1',coverage=coverage,legacy_source_checks=proofs,
        original_legacy_30_assertions_retained=True,new_protocol_stream_reader_used=True,legacy_report_headers_rewritten=False,
        native_and_factor_report_fields_joined=True,actual_runtime_and_terminal_transport_still_required=True,
        original_full_five_scope_same_database_join_still_required=True,
        full_teacher_scientific_acceptance=False,priority_training_admitted=False,full_A_K_complete=False)
