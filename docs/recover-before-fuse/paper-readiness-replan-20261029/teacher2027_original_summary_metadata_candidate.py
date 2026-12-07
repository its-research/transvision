"""Unexecuted Linux summary metadata diagnostic; never writes an acceptance.

Use the original final-dict AST statement and original summary_gate unchanged.
The completed cohort diagnostic remains a prerequisite, not a substitute for
source_gate, byte-admission registration, ledger or complete teacher admission.
"""
import argparse
import ast
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

PREREQUISITE_SHA = '2fba203fb27ac8ad315175cbfaaaee75a1590998c6bc16bb38ee0bf89eb3b941'
FREEZE_SHA = 'f36f644f5f18fad3e5ab489edbc949e93bcab4efce22749dcb90211c8c8b27f7'
MAPPED_SHA = '741e89b703b1b6c0c1f905ed9625a2b664ef2f36360e9a96ee0d07af7eb72c74'
COHORT_SHA = 'af0ea00000babfd665ff389d8733eee17418c37197ece10f96d7ff2885885d18'
TASK = 'bb9fb313fca94978973795cb3fd327e0'
RECIPE = '470f3b3c8aad30fd5363ceb87259b8d7c92e739d62aeb2c13bd79545af282f33'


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


def original_protocol(raw):
    assert hashlib.sha256(raw).hexdigest() == PREREQUISITE_SHA
    selected = []
    for n in ast.parse(raw).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and
                t.id in ('KIND', 'TRUE_FLAGS', 'FALSE_FLAGS') for t in n.targets):
            selected.append(n)
        if isinstance(n, ast.FunctionDef) and n.name in ('require', 'summary_gate'):
            selected.append(n)
    assert len(selected) == 5
    namespace = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<original-summary-protocol>', 'exec'), namespace)
    return namespace['summary_gate'], namespace['FALSE_FLAGS']


def original_final_statement(raw, expected_sha):
    assert hashlib.sha256(raw).hexdigest() == expected_sha
    tree = ast.parse(raw)
    selected = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and
                any(isinstance(t, ast.Name) and t.id == 'final' for t in n.targets)]
    assert len(selected) == 1
    node = selected[0]
    assert isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
    assert node.value.func.id == 'dict'
    false_literals = {kw.arg for n in ast.walk(tree) if isinstance(n, ast.Call)
                      for kw in n.keywords if isinstance(kw.value, ast.Constant)
                      and kw.value.value is False}
    return node, false_literals


def evaluate(driver_raw, driver_sha, prerequisite_raw, parts, model):
    assert len(parts) == len({p['sequence_id'] for p in parts}) == 46
    assert sum(p['structure']['events'] for p in parts) == 7445
    check, false_flags = original_protocol(prerequisite_raw)
    statement, false_literals = original_final_statement(driver_raw, driver_sha)
    assert set(false_flags) <= false_literals | {k for k, v in model.items() if v is False}
    binding = dict(model, task_id=TASK, recipe_sha256=RECIPE, atol=1e-8, rtol=1e-8)
    for name in false_flags:
        if name in binding:
            assert binding[name] is False
        else:
            # These are explicit original-driver non-claims, not inferred
            # acceptance of missing scientific evidence.
            assert name in false_literals
            binding[name] = False
    namespace = dict(binding=binding, results=parts, time=time,
                     started=time.monotonic(), datetime=datetime)
    exec(compile(ast.Module(body=[statement], type_ignores=[]), '<original-final-dict>', 'exec'), namespace)
    value = namespace['final']
    check(value, 2027, model)
    # Discard the original-kind transient dictionary. No acceptance/byte
    # receipt is created and its diagnostic elapsed time is not performance.
    keys = ('capacity_undecided_component_decisions', 'fresh_conditional_states',
            'fresh_predictions', 'model_output_class_recoveries',
            'actions_outside_retained_classes', 'incomplete_component_action_searches',
            'conditional_full_legal_action_search_and_declared_gap_verified')
    return dict(kind='unchanged_original_summary_metadata_diagnostic_only',
                original_final_statement_executed=True, original_summary_gate_executed=True,
                original_full_prerequisite_gate_executed=False,
                teacher_prerequisite_qualified=False, teacher_task_created=False,
                ledger_modified=False, acceptance_receipt_created=False,
                byte_admission_receipt_created=False, numerical_or_model_executed=False,
                formal_resource_comparison=False,
                counts_and_capacity_semantics={k: value[k] for k in keys})


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    for name in ('prerequisite', 'driver', 'freeze', 'mapped', 'cohort', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    a = parser.parse_args()
    assert not a.output.exists() and a.output.parent.is_dir()
    freeze = json.loads(pinned(a.freeze, FREEZE_SHA))
    driver_sha = freeze['sources']['accept_final_refit_cohort.py']
    raw = pinned(a.driver, driver_sha)
    protocol = pinned(a.prerequisite, PREREQUISITE_SHA)
    mapped = json.loads(pinned(a.mapped, MAPPED_SHA))
    cohort = json.loads(pinned(a.cohort, COHORT_SHA))
    assert cohort['original_cohort_gate_executed'] is True
    assert cohort['sequences'] == 46 and cohort['events'] == 7445
    assert cohort['mapped_source_sha256'] == MAPPED_SHA
    assert cohort['teacher_prerequisite_qualified'] is False
    model = next(v for v in freeze['final_model_bindings'] if v['seed'] == 2027)
    result = evaluate(raw, driver_sha, protocol, mapped['parts'], model)
    result.update(at=datetime.datetime.now().astimezone().isoformat(),
                  driver_sha256=driver_sha, prerequisite_sha256=PREREQUISITE_SHA,
                  mapped_sha256=MAPPED_SHA, prior_cohort_sha256=COHORT_SHA,
                  automatic_retry=False)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
