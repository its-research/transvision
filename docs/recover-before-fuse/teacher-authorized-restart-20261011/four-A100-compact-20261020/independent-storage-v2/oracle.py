"""Independent raw exclusive search witnesses and one-operation teacher labels.

No production imports or executor/decoder calls. Rebuilds legal root classes,
strict residual mass (Decimal 90), budget-zero conditional decision bounds,
18 priority features and charged prefix operations from raw SQL witnesses.
This module does not certify a dataset, full causal trajectory or trained model.
Those remain separate real-cohort/source/cache/arrival admission gates.
"""
from decimal import Decimal, localcontext
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import sqlite3
import time
import zlib

ROOT = Path('/Volumes/Data/test/recover-before-fuse')
TREE_PATH = ROOT / 'source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py'
TREE_SHA = '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'
ACTION_PATH = ROOT / 'source-freezes/rbf-independent-legal-action-search-v1-20261002/decoder.py'
ATOL = RTOL = 1e-8
EPS = 2.220446049250313e-16
WITNESS_RECIPE = 'exclusive_raw_search_before_after_probe_witness_v1'
TEACHER_SCHEMA = 'persistent_exclusive_completion_teacher_shared_probe_witness_v2'
FEATURE_RECIPE = 'causal-component-search-state-priority-v1'
TARGET_RECIPE = 'signed_weighted_model_decision_bound_reduction_per_charged_step_v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def load_module(name, path, expected_sha):
    assert sha(path) == expected_sha, 'independent reference source changed'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tree_module = load_module('frozen_root_tree_for_teacher_labels', TREE_PATH, TREE_SHA)
# The immutable action reference is separately hashed in source-freeze.json.
ACTION_SHA = '671b4e5f38d28efca254888ab47305a8b81bb2b17cb294902cfc2f0cc8b7487a'
action_module = load_module('frozen_full_action_for_teacher_labels', ACTION_PATH, ACTION_SHA)
RootTree = tree_module.IndependentRootTree
lse = tree_module.lse


def close(got, expected):
    assert math.isfinite(got) and math.isfinite(expected)
    error = abs(got - expected)
    assert error <= ATOL + RTOL * abs(expected), ('teacher arithmetic', got, expected)
    return error


def path_choices(tree, handle):
    path = []
    while handle:
        path.append(tree.p[handle][3])
        handle = tree.p[handle][1]
    return tuple(reversed(path))


def snapshot(value):
    assert value['kind'] == 'exclusive_raw_kernel_search_snapshot_v1'
    n = value['nodes']
    assert type(n) is int and n > 0 and value['revision'] == 0
    slots = [tuple(row) for row in value['slots']]
    factors = [tuple((p, w) for p, w in row) for row in value['factors']]
    prefixes = [tuple(row) for row in value['prefixes']]
    assert n == len(slots) == len(factors)
    assert len(prefixes) == value['prefix_count'] == len({row[0] for row in prefixes})
    assert [row[0] for row in prefixes] == sorted(row[0] for row in prefixes)
    assert len({(row[1], row[3]) for row in prefixes}) == len(prefixes)
    # Real source/frame slots are required by this frozen oracle. Unknown-slot
    # low-level inputs need a separately named reference, not silent admission.
    assert all(len(row) == 2 and type(row[0]) is int and row[0] >= 0 for row in slots)
    for i, row in enumerate(factors):
        assert row and row[0][0] == -1 and row == tuple(sorted(row))
        assert len(dict(row)) == len(row)
        assert all(type(p) is int and -1 <= p < i and math.isfinite(w) for p, w in row)
    active, frontier = value['active'], value['frontier']
    assert active == sorted(set(active)) and frontier == sorted(set(frontier))
    tree = RootTree(prefixes, slots, factors, value['sequence_id'])
    tree.cut(active, frontier, n)
    return tree


def residual_bound(gross, excluded, n):
    if not excluded:
        return gross
    known = lse(excluded)
    pad = 64 * EPS * max(1., abs(gross), abs(known), n, len(excluded))
    upper = math.nextafter(gross + pad, math.inf)
    lower = math.nextafter(known - pad, -math.inf)
    assert upper > lower
    with localcontext() as context:
        context.prec = 90
        g = Decimal.from_float(upper)
        raw = float(g + (Decimal(1) - (Decimal.from_float(lower) - g).exp()).ln())
    return raw + 32 * EPS * max(1., abs(raw), len(excluded))


def mass(value, tree):
    active = sorted(value['active'], key=lambda h: (-tree.weights[h], tree.p[h][7]))
    weights = [tree.weights[h] for h in active]
    retained = lse(weights) if weights else None
    regions = [residual_bound(tree.upper(h, value['nodes']),
                             [tree.weights[a] for a in active if tree.ancestor(h, a)],
                             value['nodes']) for h in value['frontier']]
    terms = regions + weights
    assert terms
    raw = lse(terms)
    upper = raw + 32 * EPS * max(1., abs(max(terms)), abs(raw), len(terms))
    eta = (0. if not regions else 1. if not active else
           max(0., min(1., -math.expm1(min(0., retained - upper)))))
    return active, weights, retained, upper, eta


def decision(value, tree, scope, config):
    active, weights, retained, upper, eta = mass(value, tree)
    if not active:
        return dict(risk_bound=1., conditional_risk=0., optimization_gap=0., eta=eta,
                    active=active, weights=weights, retained=retained)
    # The source-bound producer uses unit bounded loss when the full action
    # materialization node cap prevents conditional Bayes search. None-valued
    # conditional quantities become zero only in the original feature recipe;
    # this is a model bound, not an exact identity loss or posterior optimum.
    cap = config['max_decision_nodes']
    assert type(cap) is int and cap > 0, 'invalid action materialization node cap'
    if value['nodes'] > cap:
        assert all(tree.p[h][2] == value['nodes'] for h in active), 'incomplete retained history'
        return dict(risk_bound=1., conditional_risk=0., optimization_gap=0., eta=eta,
                    active=active, weights=weights, retained=retained)
    support = tuple(tuple(p for p, w in row) for row in tree.factors)
    result = action_module.replay_search(support, tree.slots,
                                        tuple(path_choices(tree, h) for h in active),
                                        weights, tuple(scope), 0,
                                        config['state']['paper_action_frontier'])
    return dict(risk_bound=min(1., eta + result['optimization_gap']),
                conditional_risk=result['conditional_risk'], optimization_gap=result['optimization_gap'],
                eta=eta, active=active, weights=weights, retained=retained)


def transition_weight(tree, handle, choice):
    choices = path_choices(tree, handle)
    roots = action_module.legal_roots(choices, tuple(tuple(p for p, w in r) for r in tree.factors), tree.slots)
    row = tree.factors[len(choices)]
    if choice == -1:
        return dict(row)[-1]
    return lse(w for p, w in row if p >= 0 and roots[p] == roots[choice])


def operation_result(before, after, before_tree, after_tree, operation, width, prefix_cap, frontier_cap):
    for key in ('sequence_id', 'nodes', 'revision', 'slots', 'factors'):
        assert before[key] == after[key], ('probe changed raw evidence', key)
    assert all(after_tree.p[h] == row for h, row in before_tree.p.items())
    active, frontier = set(before['active']), set(before['frontier'])
    children = {(row[1], row[3]): h for h, row in before_tree.p.items() if h}
    added = []
    next_handle = max(before_tree.p) + 1

    def child(parent, choice):
        nonlocal next_handle
        key = parent, choice
        if key not in children:
            assert next_handle in after_tree.p, 'missing independently expected probe child'
            assert after_tree.p[next_handle][1] == parent and after_tree.p[next_handle][3] == choice
            children[key] = next_handle
            added.append(next_handle)
            next_handle += 1
        return children[key]

    def promote():
        nonlocal active
        terminals = {h for h in frontier if after_tree.p[h][2] == before['nodes']}
        retained = set(sorted(active | terminals,
                              key=lambda h: (-after_tree.weights[h], after_tree.p[h][7]))[:width])
        for old in active - retained:
            if not any(after_tree.ancestor(h, old) for h in frontier):
                frontier.add(old)
        frontier.difference_update(retained)
        active = retained

    base = operation['base']
    done, limited = 0, False
    if base is not None:
        assert base in before_tree.p and operation['requested_steps'] == before['nodes'] - before_tree.p[base][2] > 0
        handle = base
        while after_tree.p[handle][2] < before['nodes']:
            choice = min(after_tree.allowed[handle], key=lambda p: (-transition_weight(after_tree, handle, p), p))
            handle = child(handle, choice)
            done += 1
        active.add(handle)
        promote()
    else:
        assert operation == dict(base=None, kind='recoverable_prefix_refinement', requested_steps=1)
        selected = None
        for h in sorted((h for h in frontier if before_tree.p[h][2] < before['nodes']),
                        key=lambda h: (-before_tree.upper(h, before['nodes']), before_tree.p[h][7])):
            choices = before_tree.allowed[h]
            missing = sum((h, p) not in children for p in choices)
            if len(frontier) - 1 + len(choices) > frontier_cap or before['prefix_count'] + missing > prefix_cap:
                limited = True
                continue
            selected = h, choices
            break
        if selected is not None:
            h, choices = selected
            frontier.remove(h)
            frontier.update(child(h, p) for p in choices)
            promote()
            done = 1
    assert set(after_tree.p) - set(before_tree.p) == set(added), 'extra probe branches'
    assert after['prefix_count'] == before['prefix_count'] + len(added) <= prefix_cap
    assert active == set(after['active']) and frontier == set(after['frontier'])
    assert len(frontier) <= frontier_cap and len(active) <= width
    return done, limited


def verify_candidate(record, context, config, load_witness):
    witness = record['probe_witness']
    component = record['component']
    assert witness['recipe'] == WITNESS_RECIPE and witness['component'] == component
    before = load_witness(witness['before_sha256'])
    after = load_witness(witness['after_sha256'])
    before_tree, after_tree = snapshot(before), snapshot(after)
    local = context['components'][str(component)]
    scope = context['scope_by_component'][str(component)]
    assert witness['scope'] == scope
    assert local['nodes'] == before['nodes'] and local['prefix_count'] == before['prefix_count']
    assert local['frontier_count'] == len(before['frontier'])
    assert len(local['members']) == before['nodes'] and len(set(local['members'])) == len(local['members'])
    total_scope = sum(len(indices) for indices in context['scope_by_component'].values())
    weight = len(scope) / total_scope if total_scope else 0.
    maximum = max(close(local['loss_weight'], weight), close(witness['loss_weight'], weight))
    assert context['expansion_budget'] == config['state']['expansion_budget']
    remaining = context['remaining']
    assert type(remaining) is int and 0 < remaining <= context['expansion_budget']
    prefix_cap = min(config['max_prefix_nodes'], before['prefix_count'] +
                     config['max_total_prefix_nodes'] - context['global_prefix_count'])
    frontier_cap = min(config['state']['max_frontier'], len(before['frontier']) +
                       config['max_total_frontier'] - context['global_frontier_count'])
    assert prefix_cap == witness['effective_prefix_cap'] and frontier_cap == witness['effective_frontier_cap']
    operation = record['operation']
    assert operation == witness['operation']
    reserve = int(not all(any(before_tree.ancestor(h, a) for h in before['frontier']) for a in before['active']))
    budget = min(remaining, config['max_prefix_nodes'] - before['prefix_count'],
                 config['max_total_prefix_nodes'] - context['global_prefix_count'])
    eligible = []
    if (len(before['frontier']) + reserve <= config['state']['max_frontier'] and
            context['global_frontier_count'] + reserve <= config['max_total_frontier']):
        for h in local['proposal_handles']:
            assert h in before_tree.p
            if 0 < before['nodes'] - before_tree.p[h][2] <= budget:
                eligible.append(h)
    expected_base = eligible[0] if eligible else None
    assert operation['base'] == expected_base, 'probe differs from current eligible proposal order'
    if expected_base is not None:
        assert operation['frontier_reserve'] == reserve
        expected_kind = ('covered_frontier_completion_proposal' if expected_base in local['completion_bases']
                         else 'covered_history_suffix_proposal')
        assert operation['kind'] == expected_kind
    first, second = decision(before, before_tree, scope, config), decision(after, after_tree, scope, config)
    logs = first['weights']
    probabilities = [math.exp(w - first['retained']) for w in logs]
    entropy = -math.fsum(p * math.log(p) for p in probabilities if p > 0) / math.log(max(2, len(logs)))
    depth = [before_tree.p[h][2] / before['nodes'] for h in before['frontier']]
    expected_features = (weight, first['eta'], first['conditional_risk'], first['optimization_gap'],
                         first['risk_bound'], entropy,
                         min(50., logs[0] - logs[1]) / 50. if len(logs) > 1 else 1.,
                         math.log1p(before['nodes']), math.log1p(len(scope)), math.log1p(len(logs)),
                         math.log1p(len(depth)), min(depth, default=1.), max(depth, default=1.),
                         remaining / max(1, context['expansion_budget']), float(expected_base is not None),
                         math.log1p(operation['requested_steps']), math.log1p(before['prefix_count']), weight * first['eta'])
    assert len(record['features']) == len(expected_features) == 18
    for got, expected in zip(record['features'], expected_features):
        maximum = max(maximum, close(got, expected))
    done, limited = operation_result(before, after, before_tree, after_tree, operation,
                                     config['state']['active_limit'], prefix_cap, frontier_cap)
    assert record['charged_steps'] == done and record['resource_limited'] == limited
    target = weight * (first['risk_bound'] - second['risk_bound']) / max(1, done)
    maximum = max(maximum, close(record['model_bound_before'], first['risk_bound']),
                  close(record['model_bound_after'], second['risk_bound']), close(record['target'], target))
    return dict(max_abs_error=maximum, charged_steps=done, operation_kind=operation['kind'],
                signed_model_progress=target, raw_witnesses=(witness['before_sha256'], witness['after_sha256']))


def verify_database(path, expected_sha256, progress=lambda v: None):
    path = Path(path)
    assert sha(path) == expected_sha256
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    started = time.monotonic()
    try:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        assert meta['schema'] == TEACHER_SCHEMA
        config = meta['config']
        assert config['state']['decision_mode'] == 'all-legal-hamming'
        assert config['residual_partition_version'] == 1
        reused = set()

        def load_witness(digest):
            row = db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?', (digest,)).fetchone()
            assert row is not None, 'teacher label missing immutable raw witness'
            raw = zlib.decompress(row[1])
            assert len(raw) == row[0] and hashlib.sha256(raw).hexdigest() == digest
            value = json.loads(raw)
            assert canonical(value) == raw
            # Bound to the database's raw current support. A rolled-back probe
            # may create prefix handles absent from the committed tree, but may
            # not change observations, slots, factor values or sequence identity.
            assert value['sequence_id'] == meta['sequence_id']
            return value

        events = labels = operations = steps = 0
        maximum = 0.
        kinds = {}
        for ordinal, prediction_raw, raw in db.execute('SELECT ordinal,prediction,audit FROM events ORDER BY ordinal'):
            prediction = json.loads(prediction_raw)
            audit = json.loads(raw)
            assert ordinal == events and audit['kind'] == TEACHER_SCHEMA
            assert audit['raw_probe_witness_recipe'] == WITNESS_RECIPE
            remaining = config['state']['expansion_budget']
            for selection in audit['allocation_trace']:
                training = selection['allocation_training']
                assert training['feature_recipe'] == FEATURE_RECIPE and training['target_recipe'] == TARGET_RECIPE
                assert training['raw_probe_witness_recipe'] == WITNESS_RECIPE
                assert training['labels_are_model_not_true_risk'] is True and training['future_or_gt_inputs'] is False
                context = training['causal_search_context']
                assert context['remaining'] == remaining and context['decision_us'] == prediction['decision_timestamp_us']
                assert sum(v['frontier_count'] for v in context['components'].values()) == context['global_frontier_count']
                assert sum(v['prefix_count'] for v in context['components'].values()) <= context['global_prefix_count']
                mapped_scope = []
                for key, local in context['components'].items():
                    c = int(key)
                    members = [g for g, in db.execute('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (c,))]
                    assert local['members'] == members[:local['nodes']]
                    mapped_scope.extend(local['members'][i] for i in context['scope_by_component'][key])
                assert sorted(mapped_scope) == sorted(audit['decision_indices'])
                records = training['candidates']
                assert [r['component'] for r in records] == sorted(set(r['component'] for r in records))
                results = {}
                for record in records:
                    c = record['component']
                    value = verify_candidate(record, context, config, load_witness)
                    before = load_witness(record['probe_witness']['before_sha256'])
                    n = before['nodes']
                    slots = list(db.execute(f'SELECT source,frame FROM pc{c}_observations WHERE i<? ORDER BY i', (n,)))
                    factors = [[] for _ in slots]
                    for i, p, w in db.execute(f'SELECT i,p,w FROM pc{c}_potentials WHERE i<? ORDER BY i,p', (n,)):
                        factors[i].append([p, w])
                    assert before['slots'] == [list(row) for row in slots] and before['factors'] == factors
                    # The complete trajectory/cache admission is a separate gate.
                    # Local label numerics do not establish source frame availability.
                    results[c] = value
                    maximum = max(maximum, value['max_abs_error'])
                    reused.update(value['raw_witnesses'])
                    labels += 1
                    kinds[value['operation_kind']] = kinds.get(value['operation_kind'], 0) + 1
                chosen = selection['component']
                assert chosen in results and selection['charged_search_steps'] == results[chosen]['charged_steps']
                remaining -= selection['charged_search_steps']
                assert remaining >= 0
                steps += selection['charged_search_steps']
                operations += 1
            assert remaining == config['state']['expansion_budget'] - audit['search_steps']
            events += 1
            if events % 25 == 0:
                progress(dict(stage='independent_exclusive_teacher_raw_labels', completed_events=events,
                              total_events=meta['state']['events'], ETA_seconds=None,
                              ETA_reason='label count and prefix sizes vary per event'))
        assert events == meta['state']['events']
        assert {h for h, in db.execute('SELECT sha FROM priority_probe_witnesses')} == reused
        assert sha(path) == expected_sha256
        return dict(kind='rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2',
                    database_sha256=expected_sha256, events=events, labels=labels,
                    actual_selected_operations=operations, actual_selected_charged_steps=steps,
                    operation_kinds=kinds, unique_raw_witnesses=len(reused), max_abs_error=maximum,
                    all_raw_probe_root_support_and_exclusive_mass_verified=True,
                    all_18_features_and_signed_targets_independently_recomputed=True,
                    all_probe_operations_and_charged_steps_reconstructed=True,
                    actual_dataset_and_full_causal_trajectory_accepted=False,
                    full_real_teacher_target_admission=False, learned_Stage2_complete=False,
                    paper_performance_complete=False, formal_interval_certificate=False,
                    atol=ATOL, rtol=RTOL, elapsed_seconds=time.monotonic() - started)
    finally:
        db.close()
