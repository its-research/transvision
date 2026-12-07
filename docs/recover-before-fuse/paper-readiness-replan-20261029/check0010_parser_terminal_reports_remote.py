"""Linux report-only reader for the original scoped-parser 0010 attempt.

This never substitutes report validation for the source-seven, archive,
transport, original model/source-index, or complete-cohort joins.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

POSTCHECK_SHA = '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
ACCEPT_SHA = '7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify_numeric_records(n, report, storage, factor, optimization, c,
                           original_postconditions, common):
    assert report['original_six_checks_complete_with_source_bound_parser'] and report['sequence_id']=='0010' and report['seed']==1337
    assert report['original_database_sha256']=='1a42ed6988c9291678eabf8b190cc799327c0efe4e951c47f463554519dd1678'
    assert report['compact_database_sha256']=='36a488223666ccdce415a3ff59e02a37d6a283d61b0871aaba80cf57ed6521d9'
    assert storage['all_raw_witness_SHA_pass'] and storage['witnesses']==24855 and storage['typed_tables']==374
    assert optimization['source_SHA']==c['optimization_sources']
    assert optimization['complete0078_control']==c['optimization']['complete0078_control']
    assert optimization['semantic_ATOL_RTOL']==[1e-8,1e-8] and optimization['original_numeric_arithmetic_unchanged']
    assert optimization['no_target_or_tree_validation_results_cached']
    stats=optimization['stats'];assert stats['verification_calls']==stats['full_tree_verifications_completed']>0
    assert stats['transformation']['reverse_transform_full_AST_equals_original']
    assert stats['transformation']['original_assert_count']==stats['transformation']['candidate_assert_count']
    assert stats['numeric_results_cached'] is stats['tree_validation_cached'] is False
    assert n['targets']['events']==124 and n['causal']['observations']==2003
    context=n['runtime_raw_cache203_context'];assert context['complete_original_sequence'] and context['sequence_id']=='0010' and context['seed']==1337
    for key,value in common.items():assert context[key]==value
    for key in ['structure','fresh_state','action','runtime_raw_cache203_context','targets']:assert n[key]['atol']==n[key]['rtol']==1e-8
    postconditions=original_postconditions(n)
    assert factor['sequence']=='0010' and factor['original_database_SHA']==report['original_database_sha256']
    assert factor['factor_report']['rows']==2003 and factor['factor_report']['atol']==factor['factor_report']['rtol']==1e-4
    return postconditions


def read_completed_reports(root, postcheck_path, frozen_source_root):
    root=Path(root).resolve(strict=True)
    postcheck_path=Path(postcheck_path).resolve(strict=True)
    assert sha(postcheck_path)==POSTCHECK_SHA
    spec=importlib.util.spec_from_file_location('original_unchanged_teacher_report_postconditions',postcheck_path)
    common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
    source_root=Path(frozen_source_root).resolve(strict=True)
    accept=source_root/'source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py'
    assert sha(accept)==ACCEPT_SHA
    common.B=source_root
    cp=root/'sequence0010-payload-cache-retry-contract.json'
    c=json.loads(cp.read_bytes())
    v=root/'output/verification'
    load=lambda name:json.loads((v/name).read_bytes())
    terminal=load('terminal.json');report=load('sequence-numeric-result.json')
    storage=load('independent-storage.json');factor=load('original-factors.json')
    optimization=load('structural-parse-optimization.json')
    assert terminal['status']=='completed' and terminal['sequence_numeric_passed'] and terminal['verified_scratch_released']
    assert terminal['contract_sha256']==report['contract_sha256']==sha(cp)
    assert sha(v/'sequence-numeric-result.json')==terminal['numeric_result_sha256'] and sha(v/'independent-storage.json')==terminal['independent_storage_sha256']
    post=verify_numeric_records(report['numeric'],report,storage,factor,optimization,c,common.original_postconditions,common.COMMON)
    assert post['source_SHA']==ACCEPT_SHA
    return dict(sequence='0010',events=124,factor_rows=2003,
                original_parser_numeric_report_conditions_passed=True,
                original_postconditions=post,semantic_tolerance=[1e-8,1e-8],
                factor_tolerance=[1e-4,1e-4],numeric_oracles_reexecuted=False,
                original7_source_SHA_join_still_required=True,
                registered_archive_recheck_still_required=True,
                contract_manifest_and_all_outputs_transport_join_still_required=True,
                full_scoped_acceptance=False,full46_accepted=False,
                priority_training_admitted=False)


if __name__=='__main__':
    import platform
    assert platform.system()=='Linux','Run this report reader on remote Linux only'
    ap=argparse.ArgumentParser()
    ap.add_argument('--job-root',required=True,type=Path)
    ap.add_argument('--frozen-postcheck',required=True,type=Path)
    ap.add_argument('--frozen-source-root',required=True,type=Path)
    a=ap.parse_args()
    print(json.dumps(read_completed_reports(a.job_root,a.frozen_postcheck,a.frozen_source_root)))
