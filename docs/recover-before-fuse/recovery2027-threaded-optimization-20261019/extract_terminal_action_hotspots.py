"""Extract actual slow children calls from independently verified terminal replay.

Replays the frozen action search, not tracker/model forward. Never reads live DBs.
Outputs are measurement inputs, not new replay or performance acceptance.
"""
import argparse
import ast
import dataclasses
import hashlib
import heapq
import json
import math
import pathlib
import sqlite3
import sys
import time

from verify_paired_replay_outputs import verify, sha

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE.parent / 'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x'


def bind_reconstructed_action(action, result, summary, committed_action, budget):
    """Require the same committed decision before exporting a timing case."""
    decision = summary['decision']
    assert decision['decision_rule'] == 'conditional_Hamming', 'fallback is not this search path'
    assert tuple(action) == tuple(committed_action), 'reconstructed action differs from committed output'
    assert type(result['action_search_steps']) is int
    assert 0 <= result['action_search_steps'] <= budget
    for key in ('action_search_steps', 'action_search_complete', 'selected_outside_active'):
        assert result[key] == decision[key], key
    for key in ('conditional_risk', 'relaxed_bayes_lower', 'optimization_gap'):
        actual, expected = result[key], decision[key]
        assert math.isfinite(actual) and math.isfinite(expected)
        assert math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-8), key
    return dict(committed_action_and_search_verified=True,
                action_search_steps=result['action_search_steps'],
                starting_shared_budget=budget,
                numeric_tolerance=dict(atol=1e-8, rtol=1e-8))


def extract(root, events, terminal, kind, ordinals, output):
    if output.exists():
        raise FileExistsError(output)
    if not ordinals or any(type(i) is not int or i < 0 for i in ordinals):
        raise ValueError('explicit event ordinals required')
    verification = verify(root, events, terminal, kind)
    source_hashes = {n: sha(SOURCE / n) for n in
                     ('identity_forest.py', 'recovery_off_tracking.py', 'paper_decision.py')}
    assert source_hashes['recovery_off_tracking.py'] == '4525e65a2a85a37c19aa5618a8cd5993d271fa4650266fbe3dcc61c1b3d465b2'
    ns = dict(dataclass=dataclasses.dataclass, math=math, heapq=heapq)
    for filename, names in [('identity_forest.py', {'IdentityNode', 'ForestFactors'}),
                            ('recovery_off_tracking.py', {'HistoryRestriction', 'RestrictedFactors'}),
                            ('paper_decision.py', {'conditional_action'})]:
        selected = [n for n in ast.parse((SOURCE / filename).read_text()).body
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
        assert len(selected) == len(names)
        exec(compile(ast.Module(body=selected, type_ignores=[]), filename, 'exec'), ns)
    sys.path.insert(0, str(HERE.parents[2] / 'tools/event_track_v2x'))
    from recovery_off_structure_oracle import replay_contexts
    db_path = (root / 'baseline.sqlite').resolve()
    before = sha(db_path)
    db = sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True)
    db.execute('pragma query_only=on')
    cases, seen = [], set()
    try:
        raw = {i: json.loads(v)['node'] for i, v in db.execute('select i,raw from observations')}
        meta = {k: json.loads(v) for k, v in db.execute('select k,v from meta')}
        for ordinal, prediction, audit, contexts in replay_contexts(db):
            if ordinal not in ordinals:
                continue
            seen.add(ordinal)
            remaining = meta['config']['state']['paper_action_budget']
            for component_index, ctx in enumerate(contexts):
                summary = ctx.summary
                n = summary['nodes']
                if not summary['active'] or n > meta['config']['max_decision_nodes']:
                    continue
                nodes = tuple(ns['IdentityNode'](**raw[g]) for g in ctx.members[:n])
                rows = tuple(tuple(r) for r in ctx.tree.factors[:n])
                factors = ns['RestrictedFactors'](ns['ForestFactors'](nodes, rows),
                                                  ns['HistoryRestriction'](ctx.clauses))
                def path(handle):
                    result = []
                    while handle:
                        row = ctx.tree.p[handle]
                        result.append(row[3]); handle = row[1]
                    return tuple(reversed(result))
                class Trace:
                    def __init__(self):
                        self.nodes, self.slowest, self.calls = nodes, None, 0
                    def roots(self, prefix):
                        return factors.roots(prefix)
                    def children(self, prefix):
                        start = time.perf_counter()
                        value = factors.children(prefix)
                        elapsed = time.perf_counter() - start
                        self.calls += 1
                        if self.slowest is None or elapsed > self.slowest[0]:
                            self.slowest = (elapsed, prefix)
                        return value
                traced = Trace()
                action, result = ns['conditional_action'](
                    traced, tuple(path(a['handle']) for a in summary['active']),
                    tuple(a['log_weight'] for a in summary['active']),
                    tuple(summary['decision_indices']), budget=remaining,
                    frontier_limit=meta['config']['state']['paper_action_frontier'])
                action_binding = bind_reconstructed_action(
                    action, result, summary, path(summary['output_handle']), remaining)
                remaining -= result['action_search_steps']
                if traced.slowest is not None:
                    elapsed, prefix = traced.slowest
                    cases.append(dict(event_ordinal=ordinal, component_index=component_index,
                                      nodes=[dataclasses.asdict(node) for node in nodes],
                                      rows=rows, clauses=ctx.clauses, prefix=prefix,
                                      committed_decision_binding=action_binding,
                                      actual_children_calls=traced.calls,
                                      selection='slowest observed call in reconstructed frozen action search',
                                      selection_seconds=elapsed,
                                      performance_measurement_qualified=False))
            assert meta['config']['state']['paper_action_budget'] - remaining == audit['action_search_steps'], 'reconstructed shared event search budget differs'
            print(json.dumps(dict(stage='event_action_inputs_extracted', ordinal=ordinal,
                                  cases=len(cases), ETA_seconds=None,
                                  ETA_reason='variable reconstruction and action costs')), flush=True)
            if seen == set(ordinals):
                break
    finally:
        db.close()
    assert seen == set(ordinals), ('missing requested events', set(ordinals) - seen)
    assert sha(db_path) == before
    payload = dict(database_sha256=before, terminal_sha256=sha(terminal),
                   independent_terminal_verification=verification,
                   frozen_source_sha256=source_hashes,
                   requested_event_ordinals=sorted(ordinals), cases=cases,
                   full_replay_speedup_qualified=False, threads_selected=False)
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    with output.open('xb') as stream:
        stream.write(encoded)
    return dict(cases=len(cases), bytes=len(encoded), sha256=hashlib.sha256(encoded).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'events', 'terminal', 'output'):
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    parser.add_argument('--kind', choices=['clearml-combined', 'clearml-projection'], required=True)
    parser.add_argument('--ordinals', type=int, nargs='+', required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.root, args.events, args.terminal, args.kind,
                             set(args.ordinals), args.output)))
