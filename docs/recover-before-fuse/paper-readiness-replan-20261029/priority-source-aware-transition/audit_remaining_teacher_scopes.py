"""Bind the original full-teacher requirements to the actual current reports.

This is source/metadata preparation only. It neither runs the missing oracles
nor promotes a target/trajectory report to a complete teacher admission.
"""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OLD = BASE / 'source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002'
FINAL = BASE / 'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
CACHE = BASE / 'source-freezes/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004/final_cache203.py'
CURRENT = HERE.parents[1] / 'teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/explicit-verification-chain-v1/source-stage-0'
PILOT = BASE / 'teacher3407-full0087-reference-complete-observation-20261028T0935'
REQUIRED = ('runtime_raw_cache203_context', 'structure', 'causal', 'fresh_state', 'action', 'targets')
MISSING = REQUIRED[:-1]


def ref(path):
    path = Path(path).absolute()
    assert not any(p.is_symlink() for p in (path, *path.parents))
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def checked(path, digest):
    record = ref(path)
    assert record['sha256'] == digest, path
    return record


def read_ref(record):
    assert ref(record['path']) == record
    return json.loads(Path(record['path']).read_bytes())


def function(path, name):
    return next(n for n in ast.parse(Path(path).read_bytes()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)


def require_supplement_contract(candidate, manifest, oracle_refs):
    """Check a future request's scope; this cannot admit numerical results."""
    assert candidate['kind'] == 'teacher3407_original_five_missing_scopes_request_v1'
    assert candidate['execution_authorized_by_this_record'] is False
    assert candidate['full_teacher_admission'] is candidate['priority_training_admitted'] is False
    assert candidate['original_report_headers_rewritten'] is False
    assert candidate['oracles'] == oracle_refs
    assert candidate['scope_order'] == list(MISSING)
    assert candidate['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert candidate['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert candidate['target_trajectory_recomputation_requested'] is False
    rows = candidate['sequences']
    expected = manifest['rows']
    assert len(rows) == len({r['sequence_id'] for r in rows}) == len(expected) == 46
    by_id = {r['sequence_id']: r for r in expected}
    assert {r['sequence_id'] for r in rows} == set(by_id)
    for row in rows:
        original = by_id[row['sequence_id']]
        database = next(m for m in original['storage']['members'] if m['path'].endswith('.sqlite'))
        assert row['source_task'] == original['source_task']
        assert row['archive_sha256'] == original['archive_sha256']
        assert row['database'] == database
        assert row['expected_events'] == original['serialized_counts']['events']
        assert row['expected_labels'] == original['serialized_counts']['labels']
        assert row['required_scope_order'] == list(MISSING)
    assert sum(r['expected_events'] for r in rows) == 7445
    assert sum(r['expected_labels'] for r in rows) == 5560061
    assert candidate['final_model_sha256'] == manifest['published_plan']['final_refit_model_sha256']
    assert candidate['checkpoint_sha256'] == manifest['published_plan']['checkpoint']['sha256']
    assert candidate['cache_manifest_sha256'] == manifest['published_plan']['cache_manifest']['sha256']


def main():
    destination = HERE / 'remaining-original-teacher-scopes-20261029.json'
    assert not destination.exists()
    pins_ref = checked(HERE / 'source-pins.json', 'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa')
    pins = read_ref(pins_ref)
    manifest = read_ref(pins['inputs']['manifest'])
    original_freeze = checked(OLD / 'source-freeze.json', '026a6693e032906fea9daf3cc6c384297d02ee2c685ad6eff0a7a920e7e540d2')
    original = read_ref(original_freeze)
    final_freeze = checked(FINAL / 'source-freeze.json', '3a1b58959479a205b56235f82fd83af78ba3a0a419e87b0678d66de3e0a6c620')
    final = read_ref(final_freeze)
    original_driver = checked(OLD / 'accept.py', original['sources']['accept.py'])
    final_driver = checked(FINAL / 'accept_final_refit_capacity_teacher.py', final['sources']['accept_final_refit_capacity_teacher.py']['sha256'])
    current_entry = checked(CURRENT / 'verify_portable_sequence_targets_candidate.py', '65b287225b98fa0b9f6442d8359778630669a444a631315b9c015e028c6e8d75')
    verify = function(original_driver['path'], 'verify_sequence')
    calls = [dict(variable=n.targets[0].id, expression=ast.unparse(n.value)) for n in verify.body
             if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)]
    assert [r['variable'] for r in calls] == ['features', 'structure', 'causal', 'fresh', 'action', 'targets']
    result = next(n for n in verify.body if isinstance(n, ast.Return)).value
    assert isinstance(result, ast.Call)
    assert [k.arg for k in result.keywords if k.arg != 'database_sha256'] == [
        'structure', 'causal', 'fresh_state', 'action', 'runtime_raw_cache203_context', 'targets']
    oracle_refs = {
        'runtime_raw_cache203_context': checked(CACHE, 'f1c2c1d5eb2b575b0029740deefb2afb37573da5302c9f1fe5ac67c792375801'),
        'structure': checked(OLD / 'teacher_structure.py', original['sources']['teacher_structure.py']),
        'causal': checked(OLD / 'teacher_causal.py', original['sources']['teacher_causal.py']),
        'fresh_state': checked(BASE / original['independent_references']['fresh']['path'], original['independent_references']['fresh']['sha256']),
        'action': checked(BASE / original['independent_references']['action']['path'], original['independent_references']['action']['sha256']),
    }
    current_verify = function(current_entry['path'], 'verify_targets')
    current_calls = [ast.unparse(n.value.func) for n in ast.walk(current_verify)
                     if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                     and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'verify_database']
    assert current_calls == ['trajectory.numeric.verify_database', 'trajectory.verify_database']
    report_ref = checked(PILOT / 'readback/output/independent-targets.json', 'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3')
    collection_ref = checked(PILOT / 'complete-pilot0087-readback.json', 'be04f5b63d1cb8afdb8a89be5de33ac500c6be0436cba8d007e61a8b702b8873')
    report = read_ref(report_ref)
    assert report['sequence_id'] == '0087' and report['events'] == 20
    assert report['numeric']['labels'] == report['trajectory']['labels'] == 17307
    assert report['original_factors']['rows'] == 442
    for key in ('numeric', 'trajectory'):
        assert report[key]['atol'] == report[key]['rtol'] == 1e-8
        assert report[key]['actual_dataset_and_full_causal_trajectory_accepted'] is False
        assert report[key]['full_real_teacher_target_admission'] is False
    assert report['original_factors']['atol'] == report['original_factors']['rtol'] == 1e-4
    assert all(k not in report for k in MISSING)
    assert report['scientific_acceptance'] is report['priority_training_admitted'] is False
    request = dict(kind='teacher3407_original_five_missing_scopes_request_v1',
        execution_authorized_by_this_record=False, full_teacher_admission=False,
        priority_training_admitted=False, original_report_headers_rewritten=False,
        scope_order=list(MISSING), oracles=oracle_refs,
        semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
        target_trajectory_recomputation_requested=False,
        final_model_sha256=manifest['published_plan']['final_refit_model_sha256'],
        checkpoint_sha256=manifest['published_plan']['checkpoint']['sha256'],
        cache_manifest_sha256=manifest['published_plan']['cache_manifest']['sha256'],
        sequences=[dict(sequence_id=r['sequence_id'], source_task=r['source_task'],
            archive_sha256=r['archive_sha256'],
            database=next(m for m in r['storage']['members'] if m['path'].endswith('.sqlite')),
            expected_events=r['serialized_counts']['events'], expected_labels=r['serialized_counts']['labels'],
            required_scope_order=list(MISSING)) for r in manifest['rows']])
    require_supplement_contract(request, manifest, oracle_refs)
    controls = []
    mutations = {
        'remove_fresh_state': lambda c: c['scope_order'].remove('fresh_state'),
        'relax_semantic_tolerance': lambda c: c.update(semantic_ATOL_RTOL=[1e-4, 1e-4]),
        'relax_factor_tolerance': lambda c: c.update(factor_ATOL_RTOL=[1e-3, 1e-3]),
        'drop_sequence': lambda c: c['sequences'].pop(),
        'duplicate_sequence': lambda c: c['sequences'].__setitem__(1, c['sequences'][0]),
        'change_database': lambda c: c['sequences'][0]['database'].update(sha256='0'*64),
        'change_producer': lambda c: c['sequences'][0].update(source_task=manifest['collection_task']),
        'change_model': lambda c: c.update(final_model_sha256='0'*64),
        'change_checkpoint': lambda c: c.update(checkpoint_sha256='0'*64),
        'change_cache': lambda c: c.update(cache_manifest_sha256='0'*64),
        'skip_causal_for_one_sequence': lambda c: c['sequences'][0]['required_scope_order'].remove('causal'),
        'rewrite_old_report': lambda c: c.update(original_report_headers_rewritten=True),
        'authorize_by_preparation': lambda c: c.update(execution_authorized_by_this_record=True),
        'claim_training_ready': lambda c: c.update(priority_training_admitted=True),
        'repeat_existing_targets': lambda c: c.update(target_trajectory_recomputation_requested=True),
    }
    for name, mutate in mutations.items():
        altered = copy.deepcopy(request)
        mutate(altered)
        try:
            require_supplement_contract(altered, manifest, oracle_refs)
        except (AssertionError, KeyError, ValueError):
            controls.append(name)
        else:
            raise AssertionError('Request mutation was accepted: ' + name)
    result = dict(kind='original_teacher_numeric_scope_gap_and_bound_supplement_preparation_v1',
        at=datetime.datetime.now().astimezone().isoformat(), entry=ref(__file__),
        source_pins=pins_ref, input_manifest=pins['inputs']['manifest'],
        original_freeze=original_freeze, final_freeze=final_freeze,
        original_driver=original_driver, final_driver=final_driver, current_entry=current_entry,
        original_verify_sequence_AST_SHA=hashlib.sha256(ast.dump(verify, include_attributes=False).encode()).hexdigest(),
        original_six_scope_calls=calls, current_target_database_calls=current_calls,
        reused0087_report=report_ref, reused0087_collection=collection_ref,
        current0087_proven_scope='20 events, 17307 target/trajectory labels, 442 factors and native stream identities only',
        missing_original_scopes=list(MISSING), original_full_six_scope_admission_proven=False,
        current45_task_completion_will_not_alone_admit_training=True,
        complete_supplement_request=request,
        synthetic_request_controls=dict(valid_original_request_passed=True, rejected_mutations=controls,
            actual_numerical_execution=False),
        remaining_before_execution=['Bind qualified compact storage to all five original oracle SQL/read contracts.',
            'Verify the complete seed3407 cache/checkpoint inputs in the actual execution environment.',
            'Collect and validate existing current-source trajectory reports before reuse; preserve all report headers.',
            'Require fresh resource admission and any applicable specific publication/execution authorization.'],
        remaining_after_execution=['Join all six scopes per database with original event/observation equality checks.',
            'Preserve two production sources and actual verifier sources in the complete teacher admission.',
            'Qualify the source-aware priority consumer, then train and independently validate checkpoint/runtime.'],
        numeric_or_model_executed=False, current_task_changed=False, historical_failure_retried=False,
        full_teacher_admission=False, priority_training_admitted=False, new_qualified_sequences=0)
    for item in [pins_ref, original_freeze, final_freeze, original_driver, final_driver, current_entry,
                 report_ref, collection_ref, *oracle_refs.values()]:
        assert ref(item['path']) == item
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    assert json.loads(destination.read_bytes()) == result
    print(json.dumps(dict(report=ref(destination), missing_scopes=list(MISSING),
        rejected_mutations=len(controls), numeric_execution=False, training_admitted=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
