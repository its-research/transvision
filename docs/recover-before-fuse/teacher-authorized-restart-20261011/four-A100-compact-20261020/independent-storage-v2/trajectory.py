"""Independent raw-search trajectory, partition, shared-cap and label audit.

Reads immutable SQL bytes; no production imports. Dataset/schedule/203-feature,
final action, conditional states and full cohort remain separate admission gates.
Software fixtures can pass this checker without acquiring a real-data claim.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import sqlite3
import time
import zlib

ROOT = Path('/Volumes/Data/test/recover-before-fuse')
NUMERIC_PATH = Path(__file__).resolve().with_name('oracle.py')
NUMERIC_SHA = '9739a20b52db010187bdf7942664df792942e56484db5ff01db27b47683963c1'
assert hashlib.sha256(NUMERIC_PATH.read_bytes()).hexdigest() == NUMERIC_SHA
spec = importlib.util.spec_from_file_location('independent_frozen_capacity_model_bound_teacher_v1', NUMERIC_PATH)
numeric = importlib.util.module_from_spec(spec)
spec.loader.exec_module(numeric)
INITIAL_RECIPE = 'exclusive_all_live_initial_search_and_catalog_v1'


def derive_partition(previous, owners, memberships, catalog, rows, old_n, n, clock):
    """Union raw parent support, allocating fresh IDs in first-new-row order."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for i in range(old_n, n):
        root(('new', i))
        for p, _ in rows[i]:
            if p < 0:
                continue
            key = ('old', owners[p]) if p < old_n else ('new', p)
            a, b = root(('new', i)), root(key)
            parent[max(a, b)] = min(a, b)
    groups = {}
    for key in tuple(parent):
        groups.setdefault(root(key), []).append(key)
    plans = sorted((tuple(sorted(v for k, v in group if k == 'old')),
                    tuple(sorted(v for k, v in group if k == 'new')))
                   for group in groups.values())
    plans.sort(key=lambda value: value[1][0])
    live = {c for c, value in catalog.items() if value['live']}
    changes = {}
    for prior, added in plans:
        assert set(prior) <= live
        if len(prior) == 1:
            component = prior[0]
            memberships[component] += list(added)
        else:
            component = max(catalog, default=0) + 1
            catalog[component] = dict(live=True, predecessors=list(prior), created_us=clock)
            memberships[component] = sorted(g for c in prior for g in memberships[c]) + list(added)
            for c in prior:
                live.remove(c)
                catalog[c]['live'] = False
            live.add(component)
        for g in memberships[component]:
            owners[g] = component
        changes[component] = dict(predecessors=list(prior), added=list(added), merge=len(prior) > 1)
    assert set(owners) == set(range(n))
    assert sorted(g for c in live for g in memberships[c]) == list(range(n))
    return sorted(live), changes


def promote(tree, active, frontier, n, width):
    terminals = {h for h in frontier if tree.p[h][2] == n}
    retained = set(sorted(active | terminals, key=lambda h: (-tree.weights[h], tree.p[h][7]))[:width])
    for h in active - retained:
        if not any(tree.ancestor(base, h) for base in frontier):
            frontier.add(h)
    frontier.difference_update(retained)
    return retained, frontier


def activate(value, old, change, members, memberships, previous, full_prefixes, config):
    tree = numeric.snapshot(value)
    n = value['nodes']
    if old is None:
        count, old_n, active, frontier, fallback = 1, 0, set(), {0}, 0
    else:
        count, old_n = old['prefix_count'], old['nodes']
        active, frontier, fallback = set(old['active']), set(old['frontier']), old['output']
        assert value['prefixes'][:count] == old['prefixes']
    original_active = set(active)
    children = {(r[1], r[3]): r[0] for r in value['prefixes'][:count] if r[0]}

    def child(h, choice):
        nonlocal count
        assert choice in tree.allowed[h], 'fallback violates raw root support or slot exclusivity'
        if (h, choice) not in children:
            assert count < len(value['prefixes']), 'missing activation child'
            r = value['prefixes'][count]
            assert r[0] == count and r[1] == h and r[3] == choice
            children[h, choice] = count
            count += 1
        return children[h, choice]

    if change and change['merge']:
        assert old is None
        inverse = {g: local for local, g in enumerate(members)}
        parents = [-1] * n
        for c in change['predecessors']:
            prior = previous[c]
            prior_tree = numeric.snapshot(prior)
            choices = numeric.path_choices(prior_tree, prior['output'])
            assert len(choices) == len(memberships[c])
            for i, p in enumerate(choices):
                parents[inverse[memberships[c][i]]] = -1 if p < 0 else inverse[memberships[c][p]]
        for choice in parents:
            fallback = child(fallback, choice)
    else:
        assert tree.p[fallback][2] == old_n
        for _ in range(n - old_n):
            fallback = child(fallback, -1)
    assert count == value['prefix_count'], 'unaccounted activation prefixes'
    assert value['prefixes'] == full_prefixes[:count], 'initial search differs from immutable committed SQL'
    if n > old_n:
        for h in active:
            if not any(tree.ancestor(base, h) for base in frontier):
                frontier.add(h)
        active = set()
        if len(frontier) > config['state']['max_frontier']:
            frontier = {0}
    active, frontier = promote(tree, active, frontier, n, config['state']['active_limit'])
    active.add(fallback)
    active, frontier = promote(tree, active, frontier, n, config['state']['active_limit'])
    assert sorted(active) == value['active'] and sorted(frontier) == value['frontier'], 'initial search discontinuity'
    if old is None:
        depth = n - len(change['added'])
        base = fallback
        while tree.p[base][2] > depth:
            base = tree.p[base][1]
        bases = {base}
    elif old_n < n:
        bases = original_active | {old['output']}
    else:
        bases = set()
    proposals = sorted(bases, key=lambda h: (-tree.weights[h], tree.p[h][7]))
    return tree, fallback, proposals


def proposal(value, tree, config, remaining, prefix_total, frontier_total, handles=None, excluded=()):
    reserve = int(not all(any(tree.ancestor(h, a) for h in value['frontier']) for a in value['active']))
    if (len(value['frontier']) + reserve > config['state']['max_frontier'] or
            frontier_total + reserve > config['max_total_frontier']):
        return None
    budget = min(remaining, config['max_prefix_nodes'] - value['prefix_count'],
                 config['max_total_prefix_nodes'] - prefix_total)
    candidates = value['frontier'] if handles is None else handles
    valid = [h for h in candidates if h not in excluded and 0 < value['nodes'] - tree.p[h][2] <= budget]
    if not valid:
        return None
    return min(valid, key=lambda h: (-tree.upper(h, value['nodes']), tree.p[h][7])) if handles is None else valid[0]


def eligible(states, trees, scopes, blocked):
    return [c for c in sorted(states) if c not in blocked and scopes[c]
            and numeric.mass(states[c], trees[c])[-1] > 0
            and any(trees[c].p[h][2] < states[c]['nodes'] for h in states[c]['frontier'])]


def verify_database(path, expected_sha256, progress=lambda value: None):
    path = Path(path)
    assert numeric.sha(path) == expected_sha256
    started = time.monotonic()
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        assert meta['schema'] == numeric.TEACHER_SCHEMA
        config = meta['config']
        assert config['state']['candidate_protocol'] == 'rbf-all-class-top64-v1'
        assert config['state']['decision_mode'] == 'all-legal-hamming'
        assert config['residual_partition_version'] == config['coverage_admission_version'] == 1
        raw = []
        factors = []
        for i, source, frame, state, arrival, payload, digest in db.execute(
                'SELECT i,source,frame,state_us,arrival_us,raw,sha FROM observations ORDER BY i'):
            assert i == len(raw) and hashlib.sha256(payload).hexdigest() == digest
            value = json.loads(payload)
            assert value['node']['source_id'] == source and value['node']['frame_id'] == frame
            assert value['state_us'] == state and value['node']['arrival_us'] == arrival
            assert 0 <= value['node']['information_us'] <= arrival and 0 <= state <= arrival
            raw.append(dict(slot=[source, frame], state=state, arrival=arrival, sha=digest))
            row = list(db.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p', (i,)))
            assert row and row[0][0] == -1 and len(dict(row)) == len(row)
            assert all(-1 <= p < i and math.isfinite(w) for p, w in row)
            factors.append(row)
        final_catalog = {c: dict(live=bool(live), predecessors=json.loads(pred), created_us=clock)
                         for c, live, pred, clock in db.execute('SELECT * FROM component_catalog ORDER BY component')}
        full_prefixes = {}
        sql_members = {}
        for c in final_catalog:
            full_prefixes[c] = [[*r[:6], bytes(r[6]).decode(), r[7]] for r in db.execute(
                f'SELECT h,parent,depth,choice,root,previous_root,jumps,sha FROM pc{c}_prefixes ORDER BY h')]
            sql_members[c] = [g for g, in db.execute(
                'SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (c,))]
        refs = set()

        def witness(digest):
            row = db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?', (digest,)).fetchone()
            assert row is not None, 'missing raw trajectory witness'
            data = zlib.decompress(row[1])
            assert len(data) == row[0] and hashlib.sha256(data).hexdigest() == digest
            value = json.loads(data)
            assert numeric.canonical(value) == data and value['sequence_id'] == meta['sequence_id']
            refs.add(digest)
            return value

        previous, catalog, memberships, owners = {}, {}, {}, {}
        events = labels = selections = selected_steps = merges = zero_scope_components = archived_max = 0
        old_n, last_clock, last_reference, maximum = 0, -1, -1, 0.
        factor_hash = hashlib.sha256()
        for ordinal, pb, ab in db.execute('SELECT ordinal,prediction,audit FROM events ORDER BY ordinal'):
            prediction, audit = json.loads(pb), json.loads(ab)
            assert ordinal == events and audit['kind'] == numeric.TEACHER_SCHEMA
            assert audit['raw_probe_witness_recipe'] == numeric.WITNESS_RECIPE
            assert not audit['rescored_rows']
            n = audit['observation_count']
            clock, reference = prediction['decision_timestamp_us'], prediction['box_reference_timestamp_us']
            assert last_reference < reference <= clock and clock >= last_clock
            assert old_n <= n <= len(raw) and audit['new_observations'] == n - old_n
            assert all(last_clock <= raw[g]['arrival'] <= clock for g in range(old_n, n))
            assert not n or max(r['arrival'] for r in raw[:n]) <= clock
            assert audit['appended_rows'] == [[list(v) for v in r] for r in factors[old_n:n]]
            for g in range(old_n, n):
                factor_hash.update(numeric.canonical([g, raw[g]['sha'], factors[g]]) + b'\n')
            assert factor_hash.hexdigest() == audit['factor_rows_sha256']
            indices = [g for g in range(n) if raw[g]['state'] >= max(0, reference - config['state']['window_us'])]
            assert audit['decision_indices'] == indices, 'default causal loss window changed'
            live, changes = derive_partition(previous, owners, memberships, catalog, factors, old_n, n, clock)
            summaries = {s['component']: s for s in audit['components']}
            assert [s['component'] for s in audit['components']] == live
            initial = audit['initial_search_witnesses']
            assert initial['recipe'] == INITIAL_RECIPE
            assert set(initial['components']) == set(initial['proposals']) == set(initial['completion_bases']) == {str(c) for c in live}
            states, trees, fallbacks, proposals, bases, scopes = {}, {}, {}, {}, {}, {}
            for c in live:
                s = summaries[c]
                members = memberships[c]
                assert members == sql_members[c][:len(members)] and len(members) == s['nodes']
                assert s['predecessors'] == (changes[c]['predecessors'] if c in changes else [c])
                assert s['merge_restart'] == bool(c in changes and changes[c]['merge'])
                scopes[c] = [i for i, g in enumerate(members) if g in indices]
                assert s['decision_indices'] == scopes[c]
                states[c] = witness(initial['components'][str(c)])
                value = states[c]
                assert value['nodes'] == len(members)
                assert value['slots'] == [raw[g]['slot'] for g in members]
                inverse = {g: i for i, g in enumerate(members)}
                expected_factors = [[[(-1 if p < 0 else inverse[p]), w] for p, w in factors[g]] for g in members]
                assert value['factors'] == expected_factors
                tree, fallback, history = activate(value, previous.get(c), changes.get(c), members,
                                                   memberships, previous, full_prefixes[c], config)
                trees[c], fallbacks[c], proposals[c], bases[c] = tree, fallback, history, set()
                assert s['fallback_handle'] == fallback
                zero_scope_components += not bool(scopes[c])
                merges += bool(c in changes and changes[c]['merge'])
            prefix_total = sum(states[c]['prefix_count'] if c in states else previous[c]['prefix_count'] for c in catalog)
            frontier_total = sum(len(v['frontier']) for v in states.values())
            expected_catalog = [dict(component=c, live=v['live'], created_us=v['created_us'],
                                     prefix_count=states[c]['prefix_count'] if c in states else previous[c]['prefix_count'])
                                for c, v in sorted(catalog.items())]
            assert initial['catalog'] == expected_catalog, 'archived/shared prefix accounting changed'
            archived_max = max(archived_max, len(catalog) - len(live))
            assert prefix_total <= config['max_total_prefix_nodes'] and frontier_total <= config['max_total_frontier']
            for c in live:
                if scopes[c]:
                    for _ in range(config['frontier_completions_per_component']):
                        h = proposal(states[c], trees[c], config, config['state']['expansion_budget'],
                                     prefix_total, frontier_total, excluded=proposals[c])
                        if h is None:
                            break
                        proposals[c].append(h)
                        bases[c].add(h)
                assert initial['proposals'][str(c)] == proposals[c]
                assert initial['completion_bases'][str(c)] == sorted(bases[c])
            remaining, blocked = config['state']['expansion_budget'], set()
            spent, proposed = dict.fromkeys(live, 0), dict.fromkeys(live, 0)
            for selection in audit['allocation_trace']:
                training = selection['allocation_training']
                assert training['feature_recipe'] == numeric.FEATURE_RECIPE and training['target_recipe'] == numeric.TARGET_RECIPE
                assert training['labels_are_model_not_true_risk'] and not training['future_or_gt_inputs']
                assert training['behavior'] == 'weighted_eta_deterministic'
                context = training['causal_search_context']
                assert context['decision_us'] == clock and context['remaining'] == remaining
                assert context['global_prefix_count'] == prefix_total and context['global_frontier_count'] == frontier_total
                assert context['scope_by_component'] == {str(c): scopes[c] for c in live}
                assert set(context['components']) == {str(c) for c in live}
                for c in live:
                    expected = dict(nodes=states[c]['nodes'], prefix_count=states[c]['prefix_count'],
                                    frontier_count=len(states[c]['frontier']), members=memberships[c],
                                    loss_weight=len(scopes[c]) / len(indices) if indices else 0.,
                                    proposal_handles=proposals[c], completion_bases=sorted(bases[c]))
                    assert context['components'][str(c)] == expected, 'current all-live search context mismatch'
                candidates = eligible(states, trees, scopes, blocked)
                records = training['candidates']
                assert [r['component'] for r in records] == candidates and remaining > 0, 'teacher omitted or added eligible candidate'
                chosen = min(candidates, key=lambda c: (-len(scopes[c]) / len(indices) * numeric.mass(states[c], trees[c])[-1], c))
                assert selection['component'] == chosen, 'teacher behavior priority changed'
                checked, after_states = {}, {}
                for record in records:
                    c = record['component']
                    before = witness(record['probe_witness']['before_sha256'])
                    assert before == states[c], 'probe before-state discontinuity'
                    result = numeric.verify_candidate(record, context, config, witness)
                    maximum = max(maximum, result['max_abs_error'])
                    checked[c] = result
                    after_states[c] = witness(record['probe_witness']['after_sha256'])
                    labels += 1
                done = checked[chosen]['charged_steps']
                assert done == selection['charged_search_steps'] and 0 <= done <= remaining
                maximum = max(maximum, numeric.close(selection['weighted_eta_before'],
                                                    len(scopes[chosen]) / len(indices) * numeric.mass(states[chosen], trees[chosen])[-1]))
                old = states[chosen]
                value = after_states[chosen]
                assert value['prefixes'] == full_prefixes[chosen][:value['prefix_count']], 'selected actual operation lacks immutable committed prefix binding'
                prefix_total += value['prefix_count'] - old['prefix_count']
                frontier_total += len(value['frontier']) - len(old['frontier'])
                states[chosen], trees[chosen] = value, numeric.snapshot(value)
                maximum = max(maximum, numeric.close(selection['eta_after'], numeric.mass(value, trees[chosen])[-1]))
                record = next(r for r in records if r['component'] == chosen)
                assert selection['work_kind'] == record['operation']['kind']
                h = record['operation']['base']
                if h is not None:
                    proposals[chosen].remove(h)
                    proposed[chosen] += done
                else:
                    spent[chosen] += done
                remaining -= done
                if not done:
                    blocked.add(chosen)
                selected_steps += done
                selections += 1
            assert remaining == 0 or not eligible(states, trees, scopes, blocked), 'allocation stopped with available work'
            assert audit['search_steps'] == config['state']['expansion_budget'] - remaining
            assert audit['total_frontier'] == frontier_total
            for c in live:
                value, tree, s = states[c], trees[c], summaries[c]
                assert sorted(r['handle'] for r in s['active']) == value['active']
                assert [r['handle'] for r in s['frontier']] == value['frontier']
                assert s['expansions'] == spent[c] and s['proposal_steps'] == proposed[c]
                # Final action decoding can materialize only its chosen legal path.
                full = dict(value, prefixes=full_prefixes[c][:s['prefix_nodes']], prefix_count=s['prefix_nodes'])
                final_tree = numeric.snapshot(full)
                output = s['output_handle']
                choices = numeric.path_choices(final_tree, output)
                assert len(choices) == value['nodes'] and final_tree.p[output][7] == s['output_sha256']
                children = {(r[1], r[3]): r[0] for r in value['prefixes'] if r[0]}
                count, h = value['prefix_count'], 0
                for p in choices:
                    if (h, p) not in children:
                        r = full['prefixes'][count]
                        assert r[0] == count and r[1] == h and r[3] == p
                        children[h, p] = count
                        count += 1
                    h = children[h, p]
                assert h == output and count == full['prefix_count'], 'unaccounted final action branches'
                assert s['decision']['action_materialization_prefixes'] == count - value['prefix_count']
                previous[c] = dict(full, output=output)
            assert audit['total_prefix_nodes'] == sum(v['prefix_count'] for v in previous.values())
            assert audit['priority_feature_rows'] == sum(len(s['allocation_training']['candidates']) for s in audit['allocation_trace'])
            old_n, last_clock, last_reference = n, clock, reference
            events += 1
            if events % 25 == 0:
                progress(dict(stage='independent_teacher_full_search_trajectory', completed_events=events,
                              total_events=meta['state']['events'], ETA_seconds=None,
                              ETA_reason='prefix sizes and label counts vary'))
        assert events == meta['state']['events'] and old_n == len(raw)
        assert catalog == final_catalog and memberships == sql_members
        for c, value in previous.items():
            assert value['prefixes'] == full_prefixes[c]
        assert {h for h, in db.execute('SELECT sha FROM priority_probe_witnesses')} == refs, 'orphan or unverified witness rows'
        assert numeric.sha(path) == expected_sha256
        return dict(kind='rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2',
                    database_sha256=expected_sha256, events=events, observations=len(raw), labels=labels,
                    actual_selected_operations=selections, actual_selected_charged_steps=selected_steps,
                    merge_events=merges, maximum_archived_components=archived_max,
                    zero_loss_scope_component_events=zero_scope_components, max_abs_error=maximum,
                    all_initial_live_states_and_archived_prefix_counts_reconstructed=True,
                    all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed=True,
                    all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed=True,
                    all_raw_probe_root_support_and_exclusive_mass_verified=True,
                    all_18_features_and_signed_targets_independently_recomputed=True,
                    all_probe_operations_and_charged_steps_reconstructed=True,
                    actual_dataset_and_full_causal_trajectory_accepted=False,
                    full_real_teacher_target_admission=False, learned_Stage2_complete=False,
                    paper_performance_complete=False, formal_interval_certificate=False,
                    atol=numeric.ATOL, rtol=numeric.RTOL, elapsed_seconds=time.monotonic() - started)
    finally:
        db.close()
