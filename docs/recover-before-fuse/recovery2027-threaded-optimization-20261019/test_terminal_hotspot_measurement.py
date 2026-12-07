"""Synthetic file-to-native integration; does not assert terminal replay acceptance."""
import ast
import copy
import dataclasses
import json
import math
import pathlib
import subprocess
import tempfile

from measure_terminal_hotspots import run, sha, SOURCE

HERE = pathlib.Path(__file__).resolve().parent
ns = dict(dataclass=dataclasses.dataclass, math=math)
classes = [n for n in ast.parse((SOURCE / 'identity_forest.py').read_text()).body
           if isinstance(n, ast.ClassDef) and n.name == 'IdentityNode']
exec(compile(ast.Module(body=classes, type_ignores=[]), 'frozen-node', 'exec'), ns)
nodes = [dataclasses.asdict(ns['IdentityNode'](str(i), i % 2, i, i, str(i))) for i in range(9)]
pins = {name: sha(SOURCE / name) for name in
        ('identity_forest.py', 'recovery_off_tracking.py', 'paper_decision.py')}
with tempfile.TemporaryDirectory() as temp:
    root = pathlib.Path(temp)
    library, inputs, output = root / 'native.so', root / 'input.json', root / 'output.json'
    subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-pthread',
                    str(HERE / 'restricted_children.cpp'), '-o', str(library)], check=True)
    cases = []
    for index, clauses in enumerate(([], [[[0, 1], [[0, 1]]]])):
        cases.append(dict(event_ordinal=index, component_index=0, nodes=nodes,
                          rows=[[[p, 0.] for p in range(-1, i)] for i in range(9)],
                          clauses=clauses, prefix=[-1] * 8,
                          committed_decision_binding=dict(
                              committed_action_and_search_verified=True,
                              action_search_steps=1, starting_shared_budget=1024,
                              numeric_tolerance=dict(atol=1e-8, rtol=1e-8))))
    evidence = {'kind': 'synthetic integration fixture', 'terminal_replay_qualified': False}
    payload = dict(cases=cases, independent_terminal_verification=evidence,
                   frozen_source_sha256=pins)
    inputs.write_text(json.dumps(payload))
    report = run(inputs, sha(inputs), library, sha(library), output, [1, 2, 4, 8], 3)
    stored = json.loads(output.read_text())
    assert stored == report and stored['input_evidence'] == evidence
    assert len(stored['cases']) == 2
    assert all(c['ordered_children_and_roots_equal'] and len(c['samples']) == 12
               and len(c['baseline_samples']) == 3 for c in stored['cases'])
    assert not stored['formal_threads_selected'] and not stored['full_replay_speedup_qualified']
    rejected = []
    for label, replacement in (
        ('missing', None),
        ('unverified', dict(committed_action_and_search_verified=False)),
        ('budget', dict(cases[0]['committed_decision_binding'], action_search_steps=1025)),
        ('tolerance', dict(cases[0]['committed_decision_binding'],
                           numeric_tolerance=dict(atol=1e-4, rtol=1e-4)))):
        invalid = copy.deepcopy(payload)
        invalid['cases'][0]['committed_decision_binding'] = replacement or {}
        inputs.write_text(json.dumps(invalid))
        rejected_output = root / (label + '.json')
        try:
            run(inputs, sha(inputs), library, sha(library), rejected_output, [1, 4], 3)
        except ValueError as error:
            assert 'committed' in str(error)
            rejected.append(label)
        else:
            raise AssertionError('invalid committed binding accepted: ' + label)
        assert not rejected_output.exists()
    payload['frozen_source_sha256']['recovery_off_tracking.py'] = '0' * 64
    inputs.write_text(json.dumps(payload))
    try:
        run(inputs, sha(inputs), library, sha(library), root / 'bad.json', [1, 4], 3)
    except ValueError as error:
        assert 'source identity' in str(error)
    else:
        raise AssertionError('changed frozen source accepted')
    assert not (root / 'bad.json').exists()
    result = dict(passed=True, synthetic_cases=2, native_samples=24, baseline_samples=6,
                  rejected_committed_bindings=rejected,
                  history_clauses_exercised=True, changed_frozen_source_rejected=True,
                  source_sha256=sha(HERE / 'measure_terminal_hotspots.py'),
                  test_sha256=sha(pathlib.Path(__file__)),
                  scope='local synthetic file/native integration; no Linux or real-event qualification',
                  formal_threads_selected=False)
    (HERE / 'terminal-hotspot-measurement-integration.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
