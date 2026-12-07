"""Read-only independent conditional-root-Hamming action search admission.

Uses immutable raw parent support, not production classes or enumerated-bank
children. The full legal action domain includes actions outside retained leaves.
Replay preserves the declared bounded search; it does not turn a stopped search
into an optimum or a floating diagnostic into an interval certificate.
"""
import hashlib, heapq, json, math, sqlite3, time
from pathlib import Path

ATOL = RTOL = 1e-8


def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def close(actual, expected):
    assert math.isfinite(actual) and math.isfinite(expected)
    error = abs(actual - expected)
    assert error <= ATOL + RTOL * abs(expected), ('conditional action arithmetic', actual, expected)
    return error


def legal_roots(action, support, slots):
    roots, used = [], set()
    assert isinstance(action, tuple) and len(action) <= len(support)
    for i, p in enumerate(action):
        assert type(p) is int and p in support[i] and -1 <= p < i
        root = i if p == -1 else roots[p]
        if slots[i][0] != -1:
            slot = (root, *slots[i])
            assert slot not in used, 'source/frame identity action collision'
            used.add(slot)
        roots.append(root)
    return tuple(roots)


def make_problem(support, slots, active, log_weights, indices):
    n = len(support)
    assert len(slots) == n and len(active) == len(log_weights) > 0
    assert len(set(active)) == len(active)
    assert len(set(indices)) == len(indices) and all(type(i) is int and 0 <= i < n for i in indices)
    for i, row in enumerate(support):
        assert tuple(sorted(row)) == row and len(set(row)) == len(row) and -1 in row
        assert all(type(p) is int and -1 <= p < i for p in row)
    root_paths = [legal_roots(a, support, slots) for a in active]
    assert all(len(a) == n for a in active) and all(math.isfinite(w) for w in log_weights)
    assert len(set(root_paths)) == len(root_paths), 'posterior classes duplicated by parent encoding'
    shift = max(log_weights)
    masses = [math.exp(w - shift) for w in log_weights]
    denominator = math.fsum(masses)
    probabilities = [m / denominator for m in masses]
    marginal = {i: {} for i in indices}
    # Sequential addition is part of the declared float64 diagnostic contract.
    for roots, probability in zip(root_paths, probabilities):
        for i in indices:
            marginal[i][roots[i]] = marginal[i].get(roots[i], 0.) + probability
    maxima = {i: max(row.values()) for i, row in marginal.items()}
    previous_slots = {}
    prior_positions = []
    for i, slot in enumerate(slots):
        prior_positions.append(tuple(previous_slots.get(slot, ())))
        previous_slots.setdefault(slot, []).append(i)
    def bound(labels):
        return max(0., math.fsum(1. - (marginal[i].get(labels[i], 0.) if i < len(labels) else maxima[i])
                                for i in indices) / max(1, len(indices)))
    return root_paths, probabilities, marginal, prior_positions, bound


def replay_search(support, slots, active, log_weights, indices, budget, frontier_limit):
    assert type(budget) is int and budget >= 0 and type(frontier_limit) is int and frontier_limit >= 1
    labels, probabilities, marginal, previous, bound = make_problem(support, slots, active, log_weights, indices)
    incumbent_index = min(range(len(active)), key=lambda k: (bound(labels[k]), active[k]))
    chosen, chosen_roots = active[incumbent_index], labels[incumbent_index]
    risk = bound(chosen_roots)
    queue = [(bound(()), (), ())]
    steps = 0
    maximum_queue = 1
    while queue and steps < budget:
        minimum, prefix, roots = queue[0]
        if minimum >= risk:
            queue.clear()
            break
        i = len(prefix)
        assert i < len(support)
        forbidden = set() if slots[i][0] == -1 else {roots[j] for j in previous[i]}
        children = []
        for p in support[i]:
            root = i if p == -1 else roots[p]
            if root not in forbidden:
                children.append((prefix + (p,), roots + (root,)))
        assert children
        if len(queue) - 1 + len(children) > frontier_limit:
            break  # Parent stays unresolved; no action domain silently deleted.
        heapq.heappop(queue)
        steps += 1
        for action, labels in children:
            lower = bound(labels)
            if len(action) == len(support):
                if (lower, action) < (risk, chosen):
                    chosen, chosen_roots, risk = action, labels, lower
            elif lower < risk:
                heapq.heappush(queue, (lower, action, labels))
        maximum_queue = max(maximum_queue, len(queue))
    lower = min(risk, queue[0][0]) if queue else risk
    return dict(action=chosen, roots=chosen_roots, conditional_risk=risk,
                relaxed_bayes_lower=lower, optimization_gap=max(0., risk - lower),
                action_search_steps=steps, action_search_complete=not queue,
                action_space='all_supported_legal_histories', selected_outside_active=chosen not in active,
                maximum_queue=maximum_queue, unresolved_prefixes=len(queue))


def path_from_prefixes(prefixes, handle):
    values, seen = [], set()
    while handle:
        assert handle not in seen and handle in prefixes
        seen.add(handle)
        parent, depth, choice = prefixes[handle]
        assert parent < handle and type(choice) is int
        values.append((depth, choice))
        handle = parent
    values.reverse()
    assert [d for d, c in values] == list(range(1, len(values) + 1))
    return tuple(c for d, c in values)


def verify_in_capacity_summary(summary, support, slots, prefixes, budget, frontier_limit, eta):
    assert summary['nodes'] == len(support)
    active = tuple(path_from_prefixes(prefixes, r['handle']) for r in summary['active'])
    weights = tuple(r['log_weight'] for r in summary['active'])
    actual = path_from_prefixes(prefixes, summary['output_handle'])
    assert len(actual) == len(support)
    legal_roots(actual, support, slots)
    decision = summary['decision']
    assert decision['action_space'] == 'all_supported_legal_histories'
    indices = tuple(summary['decision_indices'])
    if not active:
        assert actual == path_from_prefixes(prefixes, summary['fallback_handle'])
        assert decision['action_search_complete'] is False and decision['selected_outside_active'] is False
        assert decision['conditional_risk'] is decision['relaxed_bayes_lower'] is decision['optimization_gap'] is None
        assert decision['risk_bound'] == 1. and not decision.get('action_search_steps', 0)
        return dict(action_search_steps=0, outside_active=False, complete=False, max_abs_error=0., fallback=True)
    expected = replay_search(support, slots, active, weights, indices, budget, frontier_limit)
    assert decision['decision_rule'] == 'conditional_Hamming' and decision['loss'] == 'mean_identity_root_Hamming'
    assert decision['numeric_certificate'] is False
    assert actual == expected['action'], 'output differs from independently reconstructed full-action bounded search'
    for key in ('action_search_steps', 'action_search_complete', 'selected_outside_active'):
        assert decision[key] == expected[key], ('search audit mismatch', key)
    maximum = max(close(decision[k], expected[k]) for k in ('conditional_risk', 'relaxed_bayes_lower', 'optimization_gap'))
    maximum = max(maximum, close(decision['risk_bound'], min(1., eta + expected['optimization_gap'])))
    assert decision['empty_loss_scope'] == (not indices)
    assert decision['action_materialization_steps'] == len(support)
    # Every selected non-retained action must have its own separately replayed
    # state export. Fresh-state numerics remain a distinct frozen oracle's gate.
    branches = {r['handle']: r for r in summary['branches']}
    assert summary['output_handle'] in branches
    return dict(action_search_steps=expected['action_search_steps'], outside_active=expected['selected_outside_active'],
                complete=expected['action_search_complete'], max_abs_error=maximum, fallback=False,
                conditional_risk=expected['conditional_risk'], lower=expected['relaxed_bayes_lower'],
                gap=expected['optimization_gap'], maximum_queue=expected['maximum_queue'],
                unresolved_prefixes=expected['unresolved_prefixes'], chosen_action_own_state_export=True)


def verify_summary(summary, support, slots, prefixes, budget, frontier_limit, eta, max_decision_nodes):
    assert type(max_decision_nodes) is int and max_decision_nodes > 0
    n = len(support)
    if n <= max_decision_nodes or not summary['active']:
        return verify_in_capacity_summary(summary, support, slots, prefixes, budget, frontier_limit, eta)
    assert summary['nodes'] == n
    assert len(slots) == n
    for i, row in enumerate(support):
        assert tuple(sorted(set(row))) == row and -1 in row
        assert all(type(p) is int and -1 <= p < i for p in row)
    indices = summary['decision_indices']
    assert len(set(indices)) == len(indices) and all(type(i) is int and 0 <= i < n for i in indices)
    actual = path_from_prefixes(prefixes, summary['output_handle'])
    assert len(actual) == n
    legal_roots(actual, support, slots)
    assert summary['output_handle'] == summary['fallback_handle']
    active_handles = [x['handle'] for x in summary['active']]
    active = [path_from_prefixes(prefixes, h) for h in active_handles]
    assert len(set(active_handles)) == len(active_handles)
    assert all(len(a) == n for a in active)
    roots = [legal_roots(a, support, slots) for a in active]
    assert len(set(roots)) == len(roots)
    assert all(math.isfinite(x['log_weight']) for x in summary['active'])
    d = summary['decision']
    assert d['decision_rule'] == 'conditional_Hamming_capacity_undecided'
    assert d['status'] == 'undecided' and d['resource_limited'] is True and summary['resource_limited'] is True
    assert d['resource_limit_kind'] == 'full_action_materialization_nodes'
    assert d['required_nodes'] == n and d['available_nodes'] == max_decision_nodes and n > max_decision_nodes
    assert d['fallback_handle'] == summary['fallback_handle']
    assert d['risk_bound'] == 1. and d['numeric_certificate'] is False
    assert d['conditional_risk'] is d['relaxed_bayes_lower'] is d['optimization_gap'] is None
    assert d['action_search_complete'] is False and d['action_space'] == 'all_supported_legal_histories'
    assert d['empty_loss_scope'] == (not indices)
    assert d['selected_outside_active'] == (summary['output_handle'] not in active_handles)
    for key in ('action_search_steps', 'action_materialization_steps', 'action_materialization_prefixes'):
        assert type(d[key]) is int and d[key] == 0
    branches = [x['handle'] for x in summary['branches']]
    assert len(set(branches)) == len(branches) and summary['output_handle'] in branches
    return dict(action_search_steps=0, outside_active=d['selected_outside_active'], complete=False,
                max_abs_error=0., fallback=True, capacity_undecided=True, own_selected_state_export=True,
                conditional_optimality_claimed=False)


def verify_database(path, expected_sha, progress=lambda v: None):
    path = Path(path)
    assert sha(path) == expected_sha
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    started = time.monotonic()
    try:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        state = meta['config']['state']
        assert state['decision_mode'] == 'all-legal-hamming' and state['max_model_regret'] == 1.
        assert meta['state']['revision'] == 0, 'versioned factor rescoring requires separate oracle contract'
        components = {}
        for c, in db.execute('SELECT component FROM component_catalog ORDER BY component'):
            slots = list(db.execute(f'SELECT source,frame FROM pc{c}_observations ORDER BY i'))
            support = [[] for x in slots]
            for i, p in db.execute(f'SELECT i,p FROM pc{c}_potentials ORDER BY i,p'):
                support[i].append(p)
            prefixes = {h: (p, d, choice) for h, p, d, choice in db.execute(f'SELECT h,parent,depth,choice FROM pc{c}_prefixes')}
            components[c] = (tuple(tuple(row) for row in support), slots, prefixes)
        checks = steps = outside = complete = events = capacity = 0
        maximum = 0.
        for ordinal, raw in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
            audit = json.loads(raw)
            assert ordinal == events and audit['global_fallback_used'] is False
            assert audit['action_search_budget'] == state['paper_action_budget']
            remaining = state['paper_action_budget']
            values = []
            assert [s['component'] for s in audit['components']] == sorted(s['component'] for s in audit['components'])
            total_scope = len(audit['decision_indices'])
            for summary in audit['components']:
                support, slots, prefixes = components[summary['component']]
                n = summary['nodes']
                value = verify_summary(summary, support[:n], slots[:n], prefixes, remaining,
                                       state['paper_action_frontier'], summary['eta_upper'], meta['config']['max_decision_nodes'])
                remaining -= value['action_search_steps']
                assert remaining >= 0
                weight = len(summary['decision_indices']) / total_scope if total_scope else 0.
                maximum = max(maximum, close(summary['weight'], weight), value['max_abs_error'])
                values.append(weight * summary['decision']['risk_bound'])
                checks += 1
                outside += value['outside_active']
                complete += value['complete']
                capacity += value.get('capacity_undecided', False)
            event_steps = state['paper_action_budget'] - remaining
            assert audit['action_search_steps'] == event_steps
            model_bound = math.fsum(values)
            maximum = max(maximum, close(audit['model_regret_upper'], model_bound), close(audit['proposed_model_regret_upper'], model_bound))
            events += 1
            steps += event_steps
            if events % 25 == 0:
                progress(dict(stage='independent_full_legal_action_search', completed_events=events,
                              total_events=meta['state']['events'], ETA_seconds=None,
                              ETA_reason='bounded per-event search cost varies with component histories'))
        assert events == meta['state']['events'] and sha(path) == expected_sha
        return dict(kind='rbf_independent_conditional_action_search_and_capacity_undecided_scope_v1', database_sha256=expected_sha,
                    events=events, component_decisions=checks, shared_action_search_steps=steps,
                    capacity_undecided_component_decisions=capacity, capacity_undecided_counted_as_optimal=False,
                    complete_component_searches=complete, incomplete_component_searches=checks-complete,
                    actions_outside_retained_classes=outside, max_abs_arithmetic_error=maximum,
                    all_selected_actions_raw_support_legal=True, bounded_search_gap_and_shared_budget_verified=True,
                    action_domain_not_restricted_to_retained_posterior=True, own_selected_state_export_verified=True,
                    full_model_posterior_regret_independently_computed=False,
                    exact_conditional_Bayes_optimality_claimed_only_when_search_complete=True,
                    fresh_selected_state_numeric_admission=False, formal_interval_certificate=False,
                    true_risk_guarantee=False, complete_online_method_accepted=False,
                    learned_Stage2_complete=False, paper_performance_complete=False,
                    atol=ATOL, rtol=RTOL, elapsed_seconds=time.monotonic()-started)
    finally:
        db.close()
