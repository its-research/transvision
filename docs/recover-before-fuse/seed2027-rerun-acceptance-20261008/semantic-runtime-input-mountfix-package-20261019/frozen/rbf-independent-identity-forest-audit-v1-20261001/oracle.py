"""Independent read-only root-partition, cut-coverage and float64 mass audit.

No production imports. Seeded leaves inside a frontier are counted once for the
union upper bound, but fail the separate strict explicit/frontier partition gate.
Float64 arithmetic agreement is not an interval or true-posterior certificate.
"""
import bisect
import hashlib
import json
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

ATOL = RTOL = 1e-8


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024**2), b''):
            h.update(b)
    return h.hexdigest()


def lse(values):
    values = tuple(values)
    if not values:
        return -math.inf
    assert all(math.isfinite(v) for v in values)
    m = max(values)
    return m + math.log(math.fsum(math.exp(v-m) for v in values))


def close(got, expected):
    assert math.isfinite(got) and math.isfinite(expected)
    error = abs(got-expected)
    assert error <= ATOL + RTOL*abs(expected), ('mass arithmetic mismatch', got, expected)
    return error


class IndependentRootTree:
    def __init__(self, prefixes, slots, factors, sequence):
        self.p = {r[0]: r for r in prefixes}
        self.factors = factors
        self.slots = slots
        self.children = defaultdict(list)
        for h, parent, depth, choice, root, previous, jumps, sha256 in self.p.values():
            if h:
                assert parent in self.p and parent < h
                self.children[parent].append(h)
        root = self.p[0]
        assert root[1:6] == (None, 0, None, None, None)
        assert json.loads(root[6]) == [] and root[7] == digest(['persistent-forest-root', sequence])
        self.weights = {0: 0.}
        self.allowed = {}
        self.enter, self.exit = {}, {}
        self._verify()
        self.row_lse = [lse(w for p,w in row) for row in factors]

    def _verify(self):
        labels, handles, latest, by_slot = [], [0], {}, defaultdict(set)
        ticks, seen = 0, set()
        stack = [('enter', 0, None)]
        while stack:
            action, h, undo = stack.pop()
            record = self.p[h]
            if action == 'exit':
                self.exit[h] = ticks
                if h:
                    root, slot, prior = undo
                    assert labels.pop() == root and handles.pop() == h
                    by_slot[slot].remove(root)
                    if prior is None:
                        del latest[root]
                    else:
                        latest[root] = prior
                continue
            assert h not in seen
            seen.add(h)
            self.enter[h] = ticks
            ticks += 1
            h, parent, depth, choice, stored_root, previous, jumps, sha256 = record
            if h:
                i = len(labels)
                assert depth == i+1 and parent == handles[-1] and -1 <= choice < i
                row = dict(self.factors[i])
                assert choice in row
                root = i if choice == -1 else labels[choice]
                slot = self.slots[i]
                assert root not in by_slot[slot], 'same source/frame identity conflict'
                assert stored_root == root and previous == latest.get(root)
                assert choice in self.allowed[parent], 'noncanonical or illegal identity-class transition'
                expected_jumps = [parent]
                bit = 0
                while bit < len(json.loads(self.p[expected_jumps[-1]][6])):
                    expected_jumps.append(json.loads(self.p[expected_jumps[-1]][6])[bit])
                    bit += 1
                assert json.loads(jumps) == expected_jumps
                assert sha256 == digest([self.p[parent][7], i, choice, root])
                potentials = [w for p,w in self.factors[i] if p == -1] if choice == -1 else [w for p,w in self.factors[i] if p >= 0 and labels[p] == root]
                assert potentials
                self.weights[h] = math.fsum([self.weights[parent], lse(potentials)])
                undo = (root, slot, latest.get(root))
                latest[root] = h
                labels.append(root)
                handles.append(h)
                by_slot[slot].add(root)
            i = len(labels)
            groups = {}
            if i < len(self.factors):
                forbidden = by_slot[self.slots[i]]
                for p,w in self.factors[i]:
                    assert math.isfinite(w) and -1 <= p < i
                    root = i if p == -1 else labels[p]
                    if p == -1 or root not in forbidden:
                        groups.setdefault(root, p)
            self.allowed[h] = tuple(sorted(groups.values()))
            stack.append(('exit', h, undo))
            stack.extend(('enter', c, None) for c in reversed(sorted(self.children[h])))
        assert seen == set(self.p)

    def ancestor(self, a, b):
        return self.enter[a] <= self.enter[b] < self.exit[a]

    def cut(self, active, frontier, n):
        assert len(set(active)) == len(active) and len(set(frontier)) == len(frontier)
        assert not set(active) & set(frontier), 'identical explicit and frontier handle'
        assert all(self.p[h][2] == n for h in active)
        assert all(0 <= self.p[h][2] <= n for h in frontier)
        ordered = sorted(frontier, key=self.enter.__getitem__)
        intervals = [(self.enter[h], self.exit[h]) for h in ordered]
        assert all(a[1] <= b[0] for a,b in zip(intervals, intervals[1:])), 'frontier regions overlap'
        starts = [x[0] for x in intervals]
        def covered(h):
            j = bisect.bisect_right(starts, self.enter[h])-1
            return j >= 0 and self.enter[h] < intervals[j][1]
        overlaps = [h for h in active if covered(h)]
        terminals = set(frontier) | {h for h in active if not covered(h)}
        closure, parent_children = set(terminals), defaultdict(set)
        for leaf in terminals:
            h = leaf
            while h:
                parent = self.p[h][1]
                parent_children[parent].add(self.p[h][3])
                if parent in closure:
                    break
                closure.add(parent)
                h = parent
        assert 0 in closure, 'empty or disconnected coverage cut'
        for h in closure - terminals:
            assert self.p[h][2] < n
            assert parent_children[h] == set(self.allowed[h]), ('uncovered legal root class', h)
        return overlaps, [h for h in active if not covered(h)]

    def upper(self, h, n):
        depth = self.p[h][2]
        suffix = self.row_lse[depth:n]
        base = self.weights[h]
        # Recompute row relaxation with independent summation, not a producer cache.
        bound = math.fsum([base, *suffix])
        margin = 64*2.220446049250313e-16*(n-depth+1)*max(1., abs(base), math.fsum(abs(v) for v in suffix))
        return bound + margin


def audit_database(path, expected_sha256, progress=lambda x: None):
    path = Path(path)
    assert sha(path) == expected_sha256
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    started = time.monotonic()
    try:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        meta = {k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')}
        sequence = meta['sequence_id']
        assert meta['schema'] == 'persistent_covered_completion_component_identity_v1'
        assert meta['state']['revision'] == 0, 'rescore histories require independent versioned rows'
        members = {c:[g for g, in db.execute('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i',(c,))] for c, in db.execute('SELECT component FROM component_catalog')}
        owner = dict(db.execute('SELECT global_i,component FROM component_owners'))
        live = {c for c, in db.execute('SELECT component FROM component_catalog WHERE live=1')}
        count = db.execute('SELECT count(*) FROM observations').fetchone()[0]
        assert set(owner) == set(range(count)) and set(owner.values()) <= live
        assert sorted(g for c in live for g in members[c]) == list(range(count))
        for i,p in db.execute('SELECT i,p FROM potentials WHERE p>=0'):
            assert p < i and owner[i] == owner[p], 'support crosses independent live components'
        snapshots = defaultdict(list)
        previous_prediction = previous_audit = '0'*64
        previous_n = 0
        aggregate = {}
        events = 0
        for ordinal,event_id,prediction,audit in db.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal'):
            p,v = json.loads(prediction),json.loads(audit)
            assert ordinal == events and v['event_id'] == event_id and v['sequence_id'] == sequence
            assert v['kind'] == 'persistent_component_recoverable_forest_v1' and v['formal_numeric_certificate'] is False and v['true_posterior_or_metric_bound'] is False
            assert not v['rescored_rows'] and v['observation_count'] == previous_n+v['new_observations']
            assert v['configuration_sha256'] == digest(meta['config'])
            assert p['previous_commit_sha256'] == previous_prediction and v['previous_audit_sha256'] == previous_audit
            got = p.pop('commit_sha256')
            assert digest(p) == got == v['prediction_sha256']
            previous_prediction,previous_audit = got,digest(v)
            n = v['observation_count']
            admitted = []
            for s in v['components']:
                c = s['component']
                assert c in members and s['nodes'] <= len(members[c])
                admitted.extend(members[c][:s['nodes']])
                snapshots[c].append((ordinal,s))
            assert sorted(admitted) == list(range(n)), 'event component partition omits or duplicates observations'
            assert len({s['component'] for s in v['components']}) == len(v['components'])
            aggregate[ordinal] = dict(expected=v,computed=[])
            previous_n = n
            events += 1
        assert events == meta['state']['events'] and previous_n == count
        assert previous_prediction == meta['state']['prediction_sha256'] and previous_audit == meta['state']['audit_sha256']
        maximum, prefixes, checks, overlap_events, overlaps, witnesses = 0.,0,0,set(),0,[]
        for component in sorted(members):
            prefix = f'pc{component}_'
            slots = [tuple(x) for x in db.execute(f'SELECT source,frame FROM {prefix}observations ORDER BY i')]
            factors = [[] for _ in slots]
            for i,p,w in db.execute(f'SELECT i,p,w FROM {prefix}potentials ORDER BY i,p'):
                factors[i].append((p,w))
            assert all(row and row[0][0] == -1 and len(dict(row)) == len(row) for row in factors)
            tree = IndependentRootTree(db.execute(f'SELECT * FROM {prefix}prefixes').fetchall(),slots,factors,sequence)
            prefixes += len(tree.p)
            for h,revision,value in db.execute(f'SELECT h,revision,value FROM {prefix}weights'):
                assert revision == 0
                maximum = max(maximum,close(value,tree.weights[h]))
            for ordinal,s in snapshots[component]:
                n = s['nodes']
                assert s['representation'] == 'exact_root_partition_classes_with_seeded_lower_mass_v1'
                active, frontier = [r['handle'] for r in s['active']], [r['handle'] for r in s['frontier']]
                covered, uncovered = tree.cut(active,frontier,n)
                for row in s['active']:
                    assert row['sha256'] == tree.p[row['handle']][7]
                    maximum = max(maximum,close(row['log_weight'],tree.weights[row['handle']]))
                for row in s['frontier']:
                    assert row['sha256'] == tree.p[row['handle']][7] and row['depth'] == tree.p[row['handle']][2]
                    maximum = max(maximum,close(row['log_upper'],tree.upper(row['handle'],n)))
                retained = lse(tree.weights[h] for h in active)
                terms = [tree.upper(h,n) for h in frontier] + [tree.weights[h] for h in uncovered]
                raw_upper = lse(terms)
                # Independently reproduce only the documented float64 margin.
                margin = 32*2.220446049250313e-16*max(1.,abs(max(terms)),abs(raw_upper),len(terms))
                upper = raw_upper+margin
                eta = 0. if not frontier else 1. if not active else max(0.,min(1.,-math.expm1(min(0.,retained-upper))))
                if active:
                    maximum = max(maximum,close(s['log_retained'],retained))
                else:
                    assert s['log_retained'] is None
                maximum = max(maximum,close(s['log_partition_upper'],upper),close(s['eta_upper'],eta))
                assert tree.p[s['output_handle']][2] == n and tree.p[s['output_handle']][7] == s['output_sha256']
                for row in s['branches']:
                    assert tree.p[row['handle']][2] == n and tree.p[row['handle']][7] == row['sha256']
                if covered:
                    overlap_events.add(ordinal)
                    overlaps += len(covered)
                    if len(witnesses)<8:
                        h = covered[0]
                        f = next(f for f in frontier if tree.ancestor(f,h))
                        witnesses.append(dict(event_ordinal=ordinal,component=component,active_handle=h,covering_frontier_handle=f,frontier_depth=tree.p[f][2],active_depth=n))
                aggregate[ordinal]['computed'].append(dict(retained=retained,upper=upper,eta=eta,weight=s['weight'],active=bool(active)))
                checks += 1
            progress(dict(component=component,completed_components=sorted(members).index(component)+1,total_components=len(members),prefixes_checked=prefixes,component_event_snapshots_checked=checks,ETA_seconds=None,ETA_reason='remaining prefix and coverage closure work varies by component'))
        for ordinal,item in aggregate.items():
            v,values = item['expected'],item['computed']
            maximum = max(maximum,close(v['log_partition_upper'],math.fsum(x['upper'] for x in values)),close(v['weighted_truncation_risk_upper'],math.fsum(x['weight']*x['eta'] for x in values)))
            ratio = math.fsum(x['retained']-x['upper'] for x in values) if all(x['active'] for x in values) else None
            omitted = 1. if ratio is None else max(0.,min(1.,-math.expm1(min(0.,ratio))))
            maximum = max(maximum,close(v['product_omitted_mass_upper'],omitted))
        return dict(kind='rbf_independent_root_class_union_coverage_and_float64_mass_audit',database_sha256=expected_sha256,sequence_id=sequence,events=events,components=len(members),prefixes=prefixes,component_event_snapshots=checks,all_stored_prefixes_legal_and_canonical=True,all_component_union_cuts_cover_declared_legal_support=True,all_mass_arithmetic_verified=True,strict_explicit_frontier_partition_pass=overlaps==0,seeded_explicit_frontier_overlap_occurrences=overlaps,events_with_seeded_overlap=len(overlap_events),overlap_witnesses=witnesses,max_abs_arithmetic_error=maximum,atol=ATOL,rtol=RTOL,formal_interval_certificate=False,true_posterior_guarantee=False,identity_recovery_events_independently_accepted=False,all_203_features_independently_accepted=False,complete_online_method_accepted=False,paper_performance_complete=False,elapsed_seconds=time.monotonic()-started)
    finally:
        db.close()
