"""Measure terminal-extracted calls offline; never select production threads."""
import argparse
import ast
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import platform

from measure_thread_scaling import measure
from extract_terminal_action_hotspots import SOURCE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(inputs, expected_input_sha, library, expected_library_sha, output, threads, repeats):
    if output.exists():
        raise FileExistsError(output)
    if sha(inputs) != expected_input_sha or sha(library) != expected_library_sha:
        raise ValueError('measurement input or native library SHA differs')
    payload = json.loads(inputs.read_text())
    if not payload.get('cases'):
        raise ValueError('no actual action calls to measure')
    if not payload.get('independent_terminal_verification'):
        raise ValueError('terminal extraction evidence missing')
    for case in payload['cases']:
        binding = case.get('committed_decision_binding', {})
        if binding.get('committed_action_and_search_verified') is not True:
            raise ValueError('committed decision binding missing or unverified')
        steps, budget = binding.get('action_search_steps'), binding.get('starting_shared_budget')
        if type(steps) is not int or type(budget) is not int or not 0 <= steps <= budget:
            raise ValueError('committed search budget binding invalid')
        if binding.get('numeric_tolerance') != dict(atol=1e-8, rtol=1e-8):
            raise ValueError('committed decision tolerance differs')
    ns = dict(dataclass=dataclasses.dataclass, math=math)
    for name, expected in payload['frozen_source_sha256'].items():
        if pathlib.Path(name).name != name or sha(SOURCE / name) != expected:
            raise ValueError('frozen source identity differs')
    for filename, names in [('identity_forest.py', {'IdentityNode', 'ForestFactors'}),
                            ('recovery_off_tracking.py', {'HistoryRestriction', 'RestrictedFactors'})]:
        if filename not in payload['frozen_source_sha256']:
            raise ValueError('required source pin missing')
        nodes = [n for n in ast.parse((SOURCE / filename).read_text()).body
                 if isinstance(n, ast.ClassDef) and n.name in names]
        assert len(nodes) == len(names)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), ns)
    results = []
    for case in payload['cases']:
        factors = ns['RestrictedFactors'](
            ns['ForestFactors'](tuple(ns['IdentityNode'](**n) for n in case['nodes']),
                                tuple(tuple(tuple(p) for p in row) for row in case['rows'])),
            ns['HistoryRestriction'](case['clauses']))
        result = measure(factors, tuple(case['prefix']), library, threads=threads, repeats=repeats,
                         provenance=dict(input_sha256=expected_input_sha,
                                         event_ordinal=case['event_ordinal'],
                                         component_index=case['component_index'],
                                         committed_decision_binding=case['committed_decision_binding']))
        results.append(result)
        print(json.dumps(dict(stage='hotspot_measured', completed=len(results),
                              total=len(payload['cases']), ETA_seconds=None,
                              ETA_reason='different call sizes and thread costs')), flush=True)
    assert sha(inputs) == expected_input_sha and sha(library) == expected_library_sha
    here = pathlib.Path(__file__).resolve().parent
    report = dict(input_sha256=expected_input_sha, library_sha256=expected_library_sha,
                  input_evidence=payload['independent_terminal_verification'],
                  frozen_source_sha256=payload['frozen_source_sha256'],
                  database_sha256=payload.get('database_sha256'),
                  terminal_sha256=payload.get('terminal_sha256'),
                  source_sha256={n: sha(here / n) for n in
                                 ('measure_terminal_hotspots.py', 'measure_thread_scaling.py', 'threaded_factors.py')},
                  platform=platform.platform(),
                  affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                  cases=results, formal_threads_selected=False,
                  full_replay_speedup_qualified=False,
                  scope='supplied extracted calls only; no four-rank throughput qualification')
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('inputs', 'library', 'output'):
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    for name in ('input-sha256', 'library-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--threads', type=int, nargs='+', required=True)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    run(args.inputs, args.input_sha256, args.library, args.library_sha256,
        args.output, args.threads, args.repeats)
