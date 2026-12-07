"""Verify actual producer source roles without admitting priority training.

This is a source/interface preparation step. It deliberately retains the
legacy consumer's rejection. Two real producer maps are never represented as
one executed source map. Full numerical and Linux admission remain required.
"""
from pathlib import Path
import argparse
import ast
from collections import Counter
import copy
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
CONSUMER = BASE / 'source-freezes/rbf-final-refit-priority-export-consumer-v1-20261005/source'
RUNTIME_BASE = BASE / 'teacher-hotpath-candidate-v2-20261022/bundle/teacher-single-pass-comparison'
PRODUCERS = {
    '75f081a82a3a4d4eb115437c2e27e69c': RUNTIME_BASE / 'runtime-original',
    '832a23d19dec4ddab3aa07963e5f6b27': RUNTIME_BASE / 'runtime-candidate',
}
PIN_SHA = 'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa'
AUDIT_SHA = 'f3db0c83d808c2631c7260a8b88d523e48b1e382cdf9625e87ac2533af617c83'
FEATURE_MODULES = (
    'transvision/models/event_track_v2x/allocation_policy.py',
    'transvision/models/event_track_v2x/learned_component_allocation.py',
)


def ref(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), path
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read_ref(record):
    assert ref(record['path']) == record, record['path']
    return json.loads(Path(record['path']).read_bytes())


def literal(tree, name):
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def node_sha(node):
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def functions(raw):
    result = {}
    def visit(body, prefix=''):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result[prefix+n.name] = node_sha(n)
            elif isinstance(n, ast.ClassDef):
                visit(n.body, prefix+n.name+'.')
    visit(ast.parse(raw).body)
    return result


def verify_roles(expected_maps, actual_maps, rows, pinned_assignments,
                 training_only, consumer_sources, feature_interface, pinned_feature_interface):
    assert set(expected_maps) == set(actual_maps) == set(PRODUCERS), 'producer set'
    assert len(rows) == 46 and len({r['sequence_id'] for r in rows}) == 46, 'sequence coverage'
    assignments = {r['sequence_id']: r['source_task'] for r in rows}
    assert assignments == pinned_assignments, 'per-sequence producer identity'
    assert dict(Counter(assignments.values())) == {
        '75f081a82a3a4d4eb115437c2e27e69c': 11,
        '832a23d19dec4ddab3aa07963e5f6b27': 35}, 'producer sequence coverage'
    assert training_only == {
        'transvision/models/event_track_v2x/exclusive_allocation_training.py',
        'transvision/models/event_track_v2x/exclusive_priority_admission.py'}, 'training-only roles'
    assert training_only <= set(consumer_sources), 'missing consumer training source'
    assert feature_interface == pinned_feature_interface, 'feature or target interface'
    assert len(feature_interface['FEATURES']) == len(set(feature_interface['FEATURES'])) == 18
    for producer in expected_maps:
        expected, actual = expected_maps[producer], actual_maps[producer]
        assert len(expected) == len(actual) == 130, 'complete actual runtime sources'
        assert not training_only.intersection(actual), 'training roles in producer'
        assert actual == expected, 'actual runtime source SHA'
        for name in FEATURE_MODULES:
            assert actual[name] == consumer_sources[name], 'feature consumer source differs'
    return True


def controls(pristine):
    verify_roles(**pristine)
    cases = []
    first, second = PRODUCERS
    def add(name, mutate):
        value = copy.deepcopy(pristine)
        mutate(value)
        try:
            verify_roles(**value)
        except (AssertionError, KeyError):
            cases.append(dict(name=name, rejected=True))
        else:
            raise AssertionError(('invalid source roles accepted', name))
    add('missing_producer', lambda d: d['actual_maps'].pop(first))
    add('unregistered_producer', lambda d: d['actual_maps'].__setitem__('unregistered', {}))
    add('wrong_actual_SHA', lambda d: d['actual_maps'][first].__setitem__(FEATURE_MODULES[0], '0'*64))
    add('missing_runtime_file', lambda d: d['actual_maps'][first].pop(FEATURE_MODULES[0]))
    add('extra_runtime_file', lambda d: d['actual_maps'][first].__setitem__('extra.py', '0'*64))
    add('training_role_in_producer', lambda d: d['actual_maps'][first].__setitem__(next(iter(d['training_only'])), '0'*64))
    add('merged_producer_map', lambda d: d['actual_maps'].__setitem__(first, d['actual_maps'][second].copy()))
    add('consumer_runtime_substitution', lambda d: d['actual_maps'][first].update({k:v for k,v in d['consumer_sources'].items() if k not in d['training_only']}))
    add('missing_sequence', lambda d: d['rows'].pop())
    add('duplicate_sequence', lambda d: d['rows'].__setitem__(0, d['rows'][1].copy()))
    add('wrong_sequence_producer', lambda d: d['rows'][0].__setitem__('source_task', second if d['rows'][0]['source_task'] == first else first))
    add('unknown_sequence_producer', lambda d: d['rows'][0].__setitem__('source_task', 'unregistered'))
    add('missing_training_role', lambda d: d['training_only'].pop())
    add('missing_consumer_training_source', lambda d: d['consumer_sources'].pop(next(iter(d['training_only']))))
    add('reordered_features', lambda d: d['feature_interface']['FEATURES'].reverse())
    add('changed_feature_recipe', lambda d: d['feature_interface'].__setitem__('RECIPE', 'changed'))
    add('changed_target_recipe', lambda d: d['feature_interface'].__setitem__('TARGET', 'changed'))
    assert len(cases) == 17 and all(r['rejected'] for r in cases)
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    output = args.output.absolute()
    assert output.is_relative_to(BASE) and output.parent.is_dir() and not output.exists()
    assert not any(p.is_symlink() for p in (output.parent, *output.parent.parents))
    assert __debug__, 'assertion-enabled interpreter required'
    pins_ref, audit_ref = ref(HERE/'source-pins.json'), ref(HERE/'consumer-interface-audit-20261029.json')
    assert pins_ref['sha256'] == PIN_SHA and audit_ref['sha256'] == AUDIT_SHA
    pins, audit = read_ref(pins_ref), read_ref(audit_ref)
    manifest = read_ref(pins['inputs']['manifest'])
    for item in audit['allocation_source_files']:
        assert ref(item['path']) == item
    gate_ref = audit['frozen_gate']
    assert ref(gate_ref['path']) == gate_ref
    gate_raw = Path(gate_ref['path']).read_bytes()
    tree = ast.parse(gate_raw)
    training_only = literal(tree, 'TRAINING_ONLY')
    original_role_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('require', 'verify_teacher_sources')]
    ns = dict(TRAINING_ONLY=training_only)
    exec(compile(ast.fix_missing_locations(ast.Module(body=original_role_nodes, type_ignores=[])), '<unchanged-original-source-role-check>', 'exec'), ns)
    consumer_sources = {str(Path(r['path']).relative_to(CONSUMER)): r['sha256'] for r in audit['allocation_source_files']}
    expected_maps = manifest['source_bindings']['expected_runtime_sources_by_producer']
    actual_refs, actual_maps, findings = {}, {}, []
    for producer, root in PRODUCERS.items():
        actual_refs[producer] = {name: ref(root/name) for name in expected_maps[producer]}
        actual_maps[producer] = {n:r['sha256'] for n,r in actual_refs[producer].items()}
        try:
            ns['verify_teacher_sources'](actual_maps[producer], consumer_sources)
        except ValueError as error:
            assert str(error) == 'executed teacher feature or solver sources differ'
            rejection = str(error)
        else:
            raise AssertionError('do not silently admit legacy source roles')
        changes = []
        for name, consumer_sha in consumer_sources.items():
            if name in training_only or actual_maps[producer][name] == consumer_sha:
                continue
            old = functions((CONSUMER/name).read_bytes())
            new = functions((root/name).read_bytes())
            changes.append(dict(path=name, consumer_sha256=consumer_sha, actual_producer=actual_refs[producer][name],
                                changed_or_added_functions=sorted(n for n in new if new[n] != old.get(n)),
                                removed_functions=sorted(set(old)-set(new)),
                                whole_program_numerical_equivalence_claimed=False))
        findings.append(dict(producer_task=producer, files_verified=130, differing_runtime_files=changes,
                             unchanged_legacy_gate_accepted=False, unchanged_legacy_gate_rejection=rejection))
    policy_tree = ast.parse((CONSUMER/FEATURE_MODULES[0]).read_bytes())
    interface = {k:literal(policy_tree, k) for k in ('FEATURES','RECIPE','TARGET')}
    interface['FEATURES'] = list(interface['FEATURES'])
    assignments = {r['sequence_id']:r['source_task'] for r in manifest['rows']}
    args_for_checks = dict(expected_maps=expected_maps, actual_maps=actual_maps, rows=manifest['rows'],
                           pinned_assignments=assignments, training_only=training_only, consumer_sources=consumer_sources,
                           feature_interface=interface, pinned_feature_interface=copy.deepcopy(interface))
    rejection_checks = controls(args_for_checks)
    original_conditions = []
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in ('verify_teacher_sources','validate','verify_exported'):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'require':
                    original_conditions.append(dict(function=fn.name, line=node.lineno,
                        condition=ast.get_source_segment(gate_raw.decode(),node.args[0]),
                        diagnostic=ast.get_source_segment(gate_raw.decode(),node.args[1])))
    assert original_conditions == audit['original_gate_conditions'] and len(original_conditions) == 48
    # Preserve every original expression symbolically. This does not pretend
    # the legacy full-cohort receipts exist for the compact/mixed producers.
    trainer = Path(audit['frozen_trainer']['path'])
    assert ref(trainer) == audit['frozen_trainer']
    trainer_nodes = {n.name:n for n in ast.parse(trainer.read_bytes()).body if isinstance(n,ast.FunctionDef)}
    train_contract = {k:node_sha(trainer_nodes[k]) for k in ('groups','_validate_group','fit_priority','load_priority','training_binding')}
    assert ref(pins['inputs']['manifest']['path']) == pins['inputs']['manifest']
    for refs in actual_refs.values():
        assert all(ref(r['path']) == r for r in refs.values())
    output.mkdir()
    result = dict(kind='mixed_teacher_actual_source_role_preparation_v1',
        at=datetime.datetime.now().astimezone().isoformat(), entry=ref(__file__), source_pins=pins_ref,
        prior_consumer_audit=audit_ref, input_manifest=pins['inputs']['manifest'],
        actual_runtime_source_files=actual_refs, actual_runtime_source_files_full_SHA_verified=260,
        producer_sequence_assignments=assignments, producer_sequence_counts=dict(Counter(assignments.values())),
        producer_findings=findings, exact_shared_feature_modules=[ref(CONSUMER/n) for n in FEATURE_MODULES],
        feature_interface=interface, original_training_only_source_roles=sorted(training_only),
        unchanged_training_function_AST_sha256=train_contract, original_trainer=audit['frozen_trainer'],
        original_gate=gate_ref, original_gate_conditions_preserved=original_conditions,
        original_gate_condition_count=48, original_gate_conditions_executed_for_full_cohort=False,
        source_role_rejection_controls=rejection_checks,
        unchanged_legacy_consumer_compatible=False, combined_executed_source_map_created=False,
        source_namespace_rewritten=False, training_manifest_created=False,
        model_or_numerical_oracle_executed=False, numerical_acceptance_added=False,
        full46_teacher_accepted=False, priority_training_admitted=False,
        remaining=[
            'Collect both exact46 target and five-scope indexes and execute the prepared same-database six-scope join.',
            'Implement a separately versioned compact/mixed consumer boundary preserving all48 original predicates with real current evidence; do not fabricate legacy receipt or source identities.',
            'Bind existing per-sequence groups and original37/9 split to the complete current numerical evidence.',
            'Verify applicable frozen Linux runtime and scoped publication/execution authorization before training.',
            'Retain ten epochs, float64 head, equal-group MSE, Adam0.001, earliest minimum holdout selection, and independent checkpoint/runtime checks.'])
    destination = output/'actual-source-roles-and-original-gates.json'
    with destination.open('x') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
    assert json.loads(destination.read_bytes()) == result
    print(json.dumps(dict(report=ref(destination), actual_source_files_verified=260, rejection_controls=17,
                         original_gate_conditions_preserved=48, priority_training_admitted=False)))


if __name__ == '__main__':
    main()
