"""Read-only source lineage for the compact teacher consumer boundary.

No model, numerical oracle, SQLite database, transport or remote task is run.
This establishes a source relationship, never complete numerical acceptance.
"""
from pathlib import Path
import argparse
import ast
import copy
import datetime
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
FREEZES = BASE / 'source-freezes'
DOC = HERE.parents[1]
COMPACT = DOC/'teacher-witness-payload-cache-candidate-20261027/control-inputs/source/independent-storage-v2'
OLD = FREEZES/'rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002'
NUMERIC = FREEZES/'rbf-capacity-undecided-teacher-full-target-admission-v2-20261002'
FINAL = FREEZES/'rbf-final-refit-teacher-collection-target-admission-v1-20261005'
FINAL_CACHE = FREEZES/'rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004'
LEGACY = FREEZES/'rbf-final-refit-priority-export-consumer-v1-20261005/source/transvision/models/event_track_v2x/exclusive_priority_admission.py'
PINS = {
    'legacy': (LEGACY, '2e2a837e3f17360cc8831c0d0ade7258bfd4d19f5b78a6066fd9f1b0e3c0c54c'),
    'final_freeze': (FINAL/'source-freeze.json', '3a1b58959479a205b56235f82fd83af78ba3a0a419e87b0678d66de3e0a6c620'),
    'numerical_freeze': (NUMERIC/'source-freeze.json', '026a6693e032906fea9daf3cc6c384297d02ee2c685ad6eff0a7a920e7e540d2'),
    'final_driver': (FINAL/'accept_final_refit_capacity_teacher.py', '12157ddf3ee7abb5d6f2f66843cbc431a5eabb267dbc276fd28ef76cab95bb67'),
    'numerical_driver': (NUMERIC/'accept.py', '7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'),
    'original_oracle': (OLD/'oracle.py', '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'),
    'original_trajectory': (OLD/'trajectory.py', '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'),
    'compact_oracle': (COMPACT/'oracle.py', '686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'),
    'compact_trajectory': (COMPACT/'trajectory.py', '6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b'),
    'compact_adapter': (COMPACT/'compact_teacher_live_oracle_adapter.py', '3e847f20f3951e8ae79f7fc874157788e0909418eed530c60dffa83ab79070d8'),
    'reader': (DOC/'teacher-witness-payload-cache-candidate-20261027/compact_teacher_live_reader_payload_cache_candidate.py', '42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'),
    'independent_tree': (COMPACT/'frozen_tree.py', '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'),
    'independent_action': (COMPACT/'frozen_action.py', '671b4e5f38d28efca254888ab47305a8b81bb2b17cb294902cfc2f0cc8b7487a'),
    'scopes': (HERE/'remaining-original-teacher-scopes-20261029.json', 'b948ad5fc20604b79ccada2feb72f1db4f4558c2f58ca96c6b175e10c08327c7'),
    'structure_adapter': (HERE/'five-scope-compatibility-preparation-20261029/teacher_structure_shared_v2.py', '59e3d9ebc21a6210d7d0513c94ed2b1b7a1aa8ca7561246870008b5f822862a2'),
}
REPLACEMENTS = {
    'oracle': [
        ("TREE_PATH = ROOT / 'source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py'", "TREE_PATH = Path(__file__).resolve().with_name('frozen_tree.py')"),
        ("ACTION_PATH = ROOT / 'source-freezes/rbf-independent-legal-action-search-v1-20261002/decoder.py'", "ACTION_PATH = Path(__file__).resolve().with_name('frozen_action.py')"),
        ("TEACHER_SCHEMA = 'persistent_exclusive_completion_teacher_raw_probe_witness_v1'", "TEACHER_SCHEMA = 'persistent_exclusive_completion_teacher_shared_probe_witness_v2'"),
        ("kind='rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1'", "kind='rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2'"),
    ],
    'trajectory': [
        ("NUMERIC_PATH = ROOT / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/oracle.py'", "NUMERIC_PATH = Path(__file__).resolve().with_name('oracle.py')"),
        ("NUMERIC_SHA = '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'", "NUMERIC_SHA = '686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'"),
        ("kind='rbf_independent_exclusive_teacher_search_trajectory_checks_v1'", "kind='rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2'"),
    ],
}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def ref(path):
    path = Path(path).absolute()
    require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), 'ordinary source required')
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def assignments(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = value
    return result


def compare_version(original, compact, kind):
    expected = original
    for old, new in REPLACEMENTS[kind]:
        require(expected.count(old) == 1, 'unique, exact allowed source edit required')
        expected = expected.replace(old, new, 1)
    require(expected == compact, 'change beyond declared storage/path/report edits')
    left, right = ast.parse(original), ast.parse(compact)
    functions = lambda t: {n.name:n for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    a, b = functions(left), functions(right)
    require(a.keys() == b.keys(), 'function set changed')
    unchanged = [n for n in a if ast.dump(a[n], include_attributes=False) == ast.dump(b[n], include_attributes=False)]
    require(set(a)-set(unchanged) == {'verify_database'}, 'unexpected function body change')
    old_kind = REPLACEMENTS[kind][-1][0].split("'")[1]
    new_kind = REPLACEMENTS[kind][-1][1].split("'")[1]
    restored = copy.deepcopy(b['verify_database'])
    replacements = 0
    for node in ast.walk(restored):
        if isinstance(node, ast.keyword) and node.arg == 'kind' and isinstance(node.value, ast.Constant) and node.value.value == new_kind:
            node.value.value = old_kind
            replacements += 1
    require(replacements == 1, 'single report kind label required')
    require(ast.dump(restored, include_attributes=False) == ast.dump(a['verify_database'], include_attributes=False), 'numeric or assertion body changed')
    constants = assignments(right)
    if kind == 'oracle':
        require(constants['ATOL'] == constants['RTOL'] == 1e-8, 'original target tolerances')
    return dict(unchanged_helpers=unchanged, helper_count=len(unchanged),
                verify_database_AST_equal_after_only_report_kind_restore=True,
                exact_full_file_edits=[dict(old=a, new=b) for a,b in REPLACEMENTS[kind]])


def audit():
    require(not sys.flags.optimize, 'assertion-preserving interpreter')
    records = {name:ref(path) for name,(path,digest) in PINS.items()}
    require(all(records[name]['sha256'] == expected for name,(_,expected) in PINS.items()), 'pinned source bytes changed')
    legacy = assignments(ast.parse(LEGACY.read_text()))
    require(legacy['TARGET_FREEZE'] == records['final_freeze']['sha256'], 'legacy final teacher freeze')
    require(legacy['ORIGINAL_NUMERICAL_FREEZE'] == records['numerical_freeze']['sha256'], 'legacy numeric freeze')
    final_freeze = json.loads(PINS['final_freeze'][0].read_bytes())
    numeric_freeze = json.loads(PINS['numerical_freeze'][0].read_bytes())
    require(final_freeze['sources']['accept_final_refit_capacity_teacher.py']['sha256'] == records['final_driver']['sha256'], 'final driver membership')
    require(numeric_freeze['sources']['accept.py'] == records['numerical_driver']['sha256'], 'original driver membership')
    require(numeric_freeze['independent_references']['trajectory']['sha256'] == records['original_trajectory']['sha256'], 'original trajectory membership')
    old_trace = assignments(ast.parse(PINS['original_trajectory'][0].read_text()))
    require(old_trace['NUMERIC_SHA'] == records['original_oracle']['sha256'], 'original trajectory/oracle link')
    final_constants = assignments(ast.parse(PINS['final_driver'][0].read_text()))
    require(final_constants['OLD_FREEZE_SHA'] == records['numerical_freeze']['sha256'], 'final driver original freeze link')
    scopes = json.loads(PINS['scopes'][0].read_bytes())['complete_supplement_request']['oracles']
    required = {'structure', 'causal', 'fresh_state', 'action', 'runtime_raw_cache203_context'}
    require(set(scopes) == required, 'all original five scopes required')
    for name, record in scopes.items():
        require(ref(record['path']) == record, 'scope source bytes changed')
        if name in ('structure', 'causal'):
            expected = numeric_freeze['sources']['teacher_'+name+'.py']
        elif name == 'runtime_raw_cache203_context':
            expected = final_constants['FINAL_CACHE_SHA']
        else:
            expected = numeric_freeze['independent_references']['fresh' if name=='fresh_state' else name]['sha256']
        require(record['sha256'] == expected, 'original five-scope lineage differs')
    structure = Path(scopes['structure']['path']).read_bytes()
    needle = b"'persistent_exclusive_completion_teacher_raw_probe_witness_v1'}"
    replacement = needle[:-1]+b",'persistent_exclusive_completion_teacher_shared_probe_witness_v2'}"
    require(structure.count(needle) == 1 and PINS['structure_adapter'][0].read_bytes() == structure.replace(needle,replacement,1), 'only shared schema acceptance added to original structure')
    comparisons = {name:compare_version(PINS['original_'+name][0].read_text(), PINS['compact_'+name][0].read_text(), name) for name in REPLACEMENTS}
    require(comparisons['oracle']['helper_count'] == 12 and comparisons['trajectory']['helper_count'] == 5, 'complete helper coverage')
    require(all(ref(r['path']) == r for r in records.values()), 'source changed during audit')
    return dict(kind='teacher3407_compact_original_numerical_source_lineage_v1',
        at=datetime.datetime.now().astimezone().isoformat(), entry=ref(__file__),
        sources=records, original_five_scopes=scopes, comparisons=comparisons,
        legacy_target_freeze=legacy['TARGET_FREEZE'], legacy_original_numerical_freeze=legacy['ORIGINAL_NUMERICAL_FREEZE'],
        original_helper_function_count=17, numerical_and_assertion_AST_preserved=True,
        tolerances_changed=False, numerical_oracle_executed=False, model_executed=False,
        full46_numerical_evidence_established=False, priority_training_admitted=False,
        old_receipt_kind_fabricated=False, full_program_equivalence_claimed=False,
        transport_correctness_established_by_this_source_comparison=False,
        remaining=['Complete original five scopes and target/trajectory for every actual database.',
                   'Bind source-specific compact transport, existing byte proofs and actual numerical reports.',
                   'Require the separate complete46 mixed consumer and authorized Linux execution gates.'])


def controls():
    results = []
    original = PINS['original_oracle'][0].read_text()
    compact = PINS['compact_oracle'][0].read_text()
    mutations = {
        'weakened_tolerance': compact.replace('ATOL = RTOL = 1e-8', 'ATOL = RTOL = 1e-7'),
        'removed_event_assertion': compact.replace("        assert events == meta['state']['events']", "        pass"),
        'extra_report_scope_claim': compact.replace("database_sha256=expected_sha256, events=events, labels=labels,", "full46_admitted=True, database_sha256=expected_sha256, events=events, labels=labels,"),
        'changed_epsilon': compact.replace('EPS = 2.220446049250313e-16', 'EPS = 2.220446049250313e-15'),
        'changed_target_recipe': compact.replace('signed_weighted_model_decision_bound_reduction_per_charged_step_v1', 'different_target'),
        'renamed_numeric_function': compact.replace('def decision(', 'def other_decision('),
        'inherited_legacy_kind': compact.replace(REPLACEMENTS['oracle'][-1][1], REPLACEMENTS['oracle'][-1][0]),
    }
    for name, changed in mutations.items():
        require(changed != compact, 'test mutation did not change input')
        try:
            compare_version(original, changed, 'oracle')
        except ValueError:
            results.append(dict(case=name, rejected=True))
        else:
            raise AssertionError('unsafe source mutation accepted: '+name)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    require(output.is_relative_to(BASE) and output.parent.is_dir() and not output.exists(), 'new external report required')
    require(not any(p.is_symlink() for p in (output, *output.parents)), 'ordinary report destination required')
    result = audit()
    result['source_tamper_controls'] = controls()
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    require(json.loads(output.read_bytes()) == result, 'report readback')
    print(json.dumps(dict(report=ref(output), original_helpers=17,
        exact_five_scope_sources=len(result['original_five_scopes']),
        rejected_changes=len(result['source_tamper_controls']), priority_training_admitted=False)))


if __name__ == '__main__':
    main()
