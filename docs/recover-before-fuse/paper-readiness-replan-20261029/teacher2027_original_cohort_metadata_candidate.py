"""Unexecuted Linux metadata diagnostic, not an acceptance or teacher gate.

Retain the original cohort_gate body verbatim via its full-source SHA. Never
import the original module, load an oracle, mutate a ledger or launch a task.
"""
import argparse
import ast
import datetime
import hashlib
import json
from pathlib import Path
import sys

ORIGINAL_SHA = '2fba203fb27ac8ad315175cbfaaaee75a1590998c6bc16bb38ee0bf89eb3b941'
MAPPED_SHA = '741e89b703b1b6c0c1f905ed9625a2b664ef2f36360e9a96ee0d07af7eb72c74'
EXPECTED_SHA = '6fcc8359edf64ebbd271892d030fd2d954bfa808a3e8cd03704c75bcb036c7cc'
TASK = 'bb9fb313fca94978973795cb3fd327e0'
RECIPE = '470f3b3c8aad30fd5363ceb87259b8d7c92e739d62aeb2c13bd79545af282f33'
COUNTS = (
    ('capacity_undecided_component_decisions', 'conditional_action_search', 'capacity_undecided_component_decisions'),
    ('fresh_conditional_states', 'fresh_state', 'states'),
    ('fresh_predictions', 'fresh_state', 'predictions'),
    ('model_output_class_recoveries', 'structure', 'output_class_recoveries_verified'),
    ('actions_outside_retained_classes', 'conditional_action_search', 'actions_outside_retained_classes'),
    ('incomplete_component_action_searches', 'conditional_action_search', 'incomplete_component_searches'))


def pinned(path, expected):
    path = Path(path)
    assert not any(p.is_symlink() for p in (path, *path.parents))
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    assert all(getattr(before, k) == getattr(after, k)
               for k in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns'))
    assert hashlib.sha256(raw).hexdigest() == expected
    return raw


def original_cohort(raw):
    assert hashlib.sha256(raw).hexdigest() == ORIGINAL_SHA
    tree = ast.parse(raw)
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'STAGES' for t in node.targets):
            selected.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in ('require', 'cohort_gate'):
            selected.append(node)
    assert len(selected) == 3
    assert {n.name for n in selected if isinstance(n, ast.FunctionDef)} == {'require', 'cohort_gate'}
    namespace = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<unchanged-original-cohort>', 'exec'), namespace)
    return namespace['cohort_gate']


def inspect_parts(check, parts, expected_rows):
    """Inputs already independently pinned; no synthetic or default stage flags."""
    assert len(parts) == len(expected_rows) == 46
    assert len({p['sequence_id'] for p in parts}) == 46
    assert sum(p['events'] for p in expected_rows) == 7445
    identity = dict(seed=2027, task_id=TASK, recipe_sha256=RECIPE)
    byte_view = dict(identity, method='rbf', sequences=expected_rows,
                     total_nodes=sum(p['nodes'] for p in expected_rows))
    value = dict(identity)
    for dest, stage, key in COUNTS:
        values = [p[stage][key] for p in parts]
        assert all(type(v) is int and v >= 0 for v in values)
        value[dest] = sum(values)
    for key in ('checkpoint_sha256', 'final_model_sha256', 'full_NN_numeric_completion_sha256'):
        values = {p['runtime_raw_cache203_context'][key] for p in parts}
        assert len(values) == 1
        value[key] = next(iter(values))
    # No kind/acceptance flags are manufactured. This is only the original
    # cohort function, with its full identity/count/stage assertions intact.
    check(value, byte_view, parts)
    return dict(kind='unchanged_original_cohort_metadata_diagnostic_only',
                original_cohort_gate_executed=True,
                original_summary_gate_executed=False,
                original_full_prerequisite_gate_executed=False,
                teacher_prerequisite_qualified=False, teacher_task_created=False,
                ledger_modified=False, acceptance_receipt_created=False,
                numerical_or_model_executed=False,
                sequences=46, events=7445, counts={k: value[k] for k, _, _ in COUNTS},
                capacity_undecided_not_promoted_to_optimal=True)


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--mapped', required=True, type=Path)
    parser.add_argument('--expected', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert not args.output.exists() and args.output.parent.is_dir()
    raw = pinned(args.source, ORIGINAL_SHA)
    mapped = json.loads(pinned(args.mapped, MAPPED_SHA))
    expected = json.loads(pinned(args.expected, EXPECTED_SHA))
    assert mapped['mapping_only'] is True and mapped['teacher_prerequisite_qualified'] is False
    assert expected['kind'] == 'source_preserving_composed_expected_sequence_inventory_not_original_byte_receipt'
    assert expected['derived_from_semantic_check_results'] is False
    assert expected['original_missing_byte_receipt_fabricated'] is False
    result = inspect_parts(original_cohort(raw), mapped['parts'], expected['rows'])
    result.update(at=datetime.datetime.now().astimezone().isoformat(),
                  original_source_sha256=ORIGINAL_SHA, mapped_source_sha256=MAPPED_SHA,
                  expected_source_sha256=EXPECTED_SHA, automatic_retry=False)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
