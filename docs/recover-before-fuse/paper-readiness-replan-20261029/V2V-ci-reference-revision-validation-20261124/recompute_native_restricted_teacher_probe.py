"""Independently recompute a restricted teacher probe from its immutable witness."""
import hashlib
import json
import zlib

from tools.event_track_v2x import rbf_independent_recovery_off_learned_trajectory as oracle


def read_snapshot(db, pin):
    raw_bytes, payload = db.execute(
        'SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?', (pin,)).fetchone()
    raw = zlib.decompress(payload)
    if len(raw) != raw_bytes or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('restricted probe snapshot byte binding disagrees')
    return json.loads(raw)


def recompute_probe(db, row, context, causal, config):
    evidence = row['probe_witness']
    before, after = (read_snapshot(db, evidence[k]) for k in ('before_sha256', 'after_sha256'))
    return recompute_transition(row, context, causal, config, before, after)


def recompute_transition(row, context, causal, config, before, after):
    evidence = row['probe_witness']
    scope = context.summary['decision_indices']
    weight = context.summary['weight']
    operation = row['operation']
    if (evidence['recipe'] != 'exclusive_raw_search_before_after_probe_witness_v1'
            or evidence['component'] != row['component'] or evidence['operation'] != operation
            or evidence['scope'] != scope or evidence['loss_weight'] != weight
            or evidence['fallback_handle'] != context.summary['fallback_handle']):
        raise ValueError('restricted probe context disagrees with independently derived component')
    nodes = len(context.members)
    pins = {key: oracle.numeric.canonical(value) for key, value in (
        ('slots', context.tree.slots[:nodes]), ('factors', context.tree.factors[:nodes]),
        ('history_clauses', context.clauses))}
    for snapshot in (before, after):
        if snapshot['nodes'] != nodes or any(oracle.numeric.canonical(snapshot[k]) != raw for k, raw in pins.items()):
            raise ValueError('restricted probe snapshot changes committed factors or historical support')
    for values, committed in zip(before['prefixes'], range(before['prefix_count']), strict=True):
        row_before = tuple(values)
        old = context.tree.p[committed]
        if row_before[:6] != old[:6] or row_before[6].encode() != old[6] or row_before[7] != old[7]:
            raise ValueError('restricted probe before-state prefix differs from committed storage')
    before_tree, after_tree = oracle.snapshot(before), oracle.snapshot(after)
    cap_prefix = min(config['max_prefix_nodes'],
                     before['prefix_count'] + config['max_total_prefix_nodes'] - causal['global_prefix_count'])
    cap_frontier = min(config['state']['max_frontier'],
                       len(before['frontier']) + config['max_total_frontier'] - causal['global_frontier_count'])
    if (evidence['effective_prefix_cap'], evidence['effective_frontier_cap']) != (cap_prefix, cap_frontier):
        raise ValueError('restricted probe capacity disagrees')
    done, limited = oracle.numeric.operation_result(before, after, before_tree, after_tree, operation,
                                                      config['state']['active_limit'], cap_prefix, cap_frontier)
    if (done, limited) != (row['charged_steps'], row['resource_limited']):
        raise ValueError('restricted probe charging disagrees with independent operation')
    features = oracle.features(before, before_tree, scope, weight, operation, causal['remaining'], config)
    before_bound = features[4]
    after_bound = oracle.decision(after, after_tree, scope, config)['risk_bound']
    target = weight * (before_bound - after_bound) / max(1, done)
    errors = [oracle.numeric.close(actual, expected) for actual, expected in zip(row['features'], features, strict=True)]
    errors.extend(oracle.numeric.close(actual, expected) for actual, expected in (
        (row['model_bound_before'], before_bound), (row['model_bound_after'], after_bound), (row['target'], target)))
    return max(errors)


class SearchTrajectory:
    """Link each probe to the initial state or prior selected operation."""
    def __init__(self, db, config):
        self.config = config
        self.db = db
        self.previous = {}
        self.catalog = {}
        self.witness_pins = set()
        self.events = 0

    def load(self, pin):
        self.witness_pins.add(pin)
        return read_snapshot(self.db, pin)

    def verify_event(self, prediction, audit, contexts):
        config = self.config
        ref = oracle.search_reference
        initial = audit['initial_search_witnesses']
        live = {ctx.summary['component']: ctx for ctx in contexts}
        keys = {str(c) for c in live}
        assert initial['recipe'] == 'exclusive_all_live_initial_search_and_catalog_v1'
        assert all(set(initial[k]) == keys for k in ('components', 'proposals', 'completion_bases'))
        previous = self.previous
        memberships = {c: v['members'] for c, v in previous.items()}
        memberships.update((c, list(ctx.members)) for c, ctx in live.items())
        clock = prediction['decision_timestamp_us']
        scope = [g for g, s in self.db.execute('SELECT i,state_us FROM observations WHERE i<? ORDER BY i',
                                                (audit['observation_count'],))
                 if s >= max(0, prediction['box_reference_timestamp_us'] - config['state']['window_us'])]
        assert audit['decision_indices'] == scope
        states, trees, proposals, bases, scopes, full_rows = {}, {}, {}, {}, {}, {}
        for c, ctx in live.items():
            summary = ctx.summary
            state = self.load(initial['components'][str(c)])
            count = len(ctx.members)
            rows = [[*r[:6], bytes(r[6]).decode(), r[7]]
                    for r in (ctx.tree.p[h] for h in range(summary['prefix_nodes']))]
            declared = dict(state, history_clauses=ctx.clauses, members=list(ctx.members),
                            slots=list(ctx.tree.slots[:count]), factors=list(ctx.tree.factors[:count]))
            for label in ('history_clauses', 'slots', 'factors'):
                assert oracle.numeric.canonical(state[label]) == oracle.numeric.canonical(declared[label])
            assert state['nodes'] == count
            assert state['prefixes'] == rows[:state['prefix_count']]
            old = previous.get(c)
            predecessors = summary['predecessors']
            added = set(ctx.members).difference(*(previous[h]['members'] for h in predecessors))
            change = dict(predecessors=predecessors, merge=summary['merge_restart'], added=added) if old is None or added else None
            rebuilt, tree, fallback, history = oracle.initial_state(
                declared, old, change, list(ctx.members), memberships, previous, rows, config)
            assert oracle.numeric.canonical(rebuilt) == oracle.numeric.canonical(declared), 'teacher initial search state differs'
            assert summary['fallback_handle'] == fallback
            states[c], trees[c], proposals[c], bases[c] = declared, tree, history, set()
            scopes[c] = summary['decision_indices']
            full_rows[c] = rows
            if c not in self.catalog:
                self.catalog[c] = dict(component=c, live=True, created_us=clock, prefix_count=0)
        for c, record in self.catalog.items():
            record['live'] = c in live
            if c in live:
                record['prefix_count'] = states[c]['prefix_count']
        assert initial['catalog'] == [self.catalog[c] for c in sorted(self.catalog)]
        prefix = sum(c['prefix_count'] for c in self.catalog.values())
        frontier = sum(len(s['frontier']) for s in states.values())
        assert prefix <= config['max_total_prefix_nodes'] and frontier <= config['max_total_frontier']
        remaining = budget = config['state']['expansion_budget']
        for c in live:
            if scopes[c]:
                for _ in range(config['frontier_completions_per_component']):
                    h = ref.proposal(states[c], trees[c], config, remaining, prefix, frontier, excluded=proposals[c])
                    if h is None:
                        break
                    proposals[c].append(h)
                    bases[c].add(h)
            assert initial['proposals'][str(c)] == proposals[c]
            assert initial['completion_bases'][str(c)] == sorted(bases[c])

        maximum = 0.
        blocked = set()
        for selection in audit['allocation_trace']:
            training = selection['allocation_training']
            causal = training['causal_search_context']
            expected = dict(decision_us=clock, remaining=remaining, expansion_budget=budget,
                            global_prefix_count=prefix, global_frontier_count=frontier,
                            scope_by_component={str(c): scopes[c] for c in live},
                            components={str(c): dict(nodes=states[c]['nodes'],
                                prefix_count=states[c]['prefix_count'], frontier_count=len(states[c]['frontier']),
                                members=memberships[c], loss_weight=live[c].summary['weight'],
                                proposal_handles=proposals[c], completion_bases=sorted(bases[c])) for c in live})
            assert causal == expected, 'teacher step has a different causal budget or proposal state'
            eligible = ref.eligible(states, trees, scopes, blocked)
            records = training['candidates']
            assert remaining > 0 and [r['component'] for r in records] == eligible and eligible, 'eligible teacher candidates differ'
            scores = {c: live[c].summary['weight'] * oracle.numeric.mass(states[c], trees[c])[-1] for c in eligible}
            chosen = min(scores, key=lambda c: (-scores[c], c))
            assert selection['component'] == chosen, 'independently reconstructed teacher selection differs'
            maximum = max(maximum, oracle.numeric.close(selection['weighted_eta_before'], scores[chosen]))
            for row in records:
                c = row['component']
                operation = oracle.next_operation(states[c], trees[c], config, remaining, prefix, frontier, proposals[c], bases[c])
                assert row['operation'] == operation, 'teacher proposal order differs'
                evidence = row['probe_witness']
                before, after = (self.load(evidence[k]) for k in ('before_sha256', 'after_sha256'))
                before['members'] = after['members'] = memberships[c]
                assert oracle.numeric.canonical(before) == oracle.numeric.canonical(states[c]), 'teacher before-state discontinuity'
                maximum = max(maximum, recompute_transition(row, live[c], causal, config, before, after))
                if c == chosen:
                    selected = after, row
            after, row = selected
            assert after['prefixes'] == full_rows[chosen][:after['prefix_count']]
            prefix += after['prefix_count'] - states[chosen]['prefix_count']
            frontier += len(after['frontier']) - len(states[chosen]['frontier'])
            states[chosen], trees[chosen] = after, oracle.snapshot(after)
            maximum = max(maximum, oracle.numeric.close(
                selection['eta_after'], oracle.numeric.mass(after, trees[chosen])[-1]))
            assert prefix <= config['max_total_prefix_nodes'] and frontier <= config['max_total_frontier']
            done = row['charged_steps']
            assert 0 <= done <= remaining and done == selection['charged_search_steps']
            remaining -= done
            if not done:
                blocked.add(chosen)
            h = row['operation']['base']
            if h is not None:
                proposals[chosen].remove(h)
        assert not remaining or not ref.eligible(states, trees, scopes, blocked), 'eligible teacher work omitted'
        assert audit['search_steps'] == budget - remaining
        assert audit['total_frontier'] == frontier
        for c, ctx in live.items():
            summary = ctx.summary
            state = states[c]
            assert state['active'] == sorted(r['handle'] for r in summary['active'])
            assert state['frontier'] == [r['handle'] for r in summary['frontier']]
            count = summary['prefix_nodes']
            extra = count - state['prefix_count']
            assert 0 <= extra == summary['decision']['action_materialization_prefixes']
            chosen = summary['output_handle']
            handle, next_prefix = 0, state['prefix_count']
            children = {(r[1], r[3]): r[0] for r in state['prefixes'] if r[0]}
            for parent in oracle.numeric.path_choices(ctx.tree, chosen):
                if (handle, parent) not in children:
                    row = full_rows[c][next_prefix]
                    assert row[:2] == [next_prefix, handle] and row[3] == parent
                    children[handle, parent] = next_prefix
                    next_prefix += 1
                handle = children[handle, parent]
            assert handle == chosen and next_prefix == count, 'unexpected teacher action prefix materialization'
            self.catalog[c]['prefix_count'] = count
            states[c] = dict(state, prefixes=full_rows[c], prefix_count=count, output=summary['output_handle'])
        assert sum(c['prefix_count'] for c in self.catalog.values()) == audit['total_prefix_nodes']
        self.previous = states
        self.events += 1
        return maximum

    def finish(self):
        assert {pin for pin, in self.db.execute('SELECT sha FROM priority_probe_witnesses')} == self.witness_pins
