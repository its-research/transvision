"""Independently reread original bytes and recompute via undirected components.

Does not import the new audit or any production code. This is a four-node
frozen-factor model calculation, not a model execution or sequence replay.
"""
from pathlib import Path
from collections import defaultdict
import datetime
import hashlib
import itertools
import json
import math
import sqlite3
import tarfile

HERE = Path(__file__).resolve().parent
REPORT = HERE / 'fixed0002-event3-exact-support-and-claim-scope.json'
EXPECTED = 'd1fc82c3e675be1c760c22821d933f0b94b8010a0fcb01fc856501004b69859a'
OUT = HERE / 'independent-support-enumeration-readback.json'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def roots_from_edges(edges):
    """Connected components of parent edges, labeled by their first vertex."""
    sets = [{i} for i in range(len(edges))]
    for i, p in enumerate(edges):
        assert -1 <= p < i
        if p >= 0:
            a = next(s for s in sets if i in s)
            b = next(s for s in sets if p in s)
            if a is not b:
                joined = a | b
                sets.remove(a)
                sets.remove(b)
                sets.append(joined)
    return tuple(min(next(s for s in sets if i in s)) for i in range(len(edges)))


def decode(db, component, handle):
    choices, stored, digests = [], [], []
    while handle:
        row = db.execute(f'SELECT parent,choice,root,sha FROM pc{component}_prefixes WHERE h=?', (handle,)).fetchone()
        assert row and row[0] < handle
        choices.append(row[1]); stored.append(row[2]); digests.append(row[3])
        handle = row[0]
    choices.reverse(); stored.reverse(); digests.reverse()
    roots = roots_from_edges(choices)
    assert roots == tuple(stored)
    prior = db.execute(f'SELECT sha FROM pc{component}_prefixes WHERE h=0').fetchone()[0]
    for i, choice in enumerate(choices):
        assert digests[i] == hashlib.sha256(canonical([prior, i, choice, roots[i]])).hexdigest()
        prior = digests[i]
    return roots


def main():
    assert not OUT.exists() and sha(REPORT) == EXPECTED
    r = json.loads(REPORT.read_bytes())
    assert r['entry_sha256'] == sha(HERE / 'audit_support.py')
    for p, expected in r['source_sha256'].items():
        assert sha(p) == expected, p
    source = next(Path(p) for p in r['source_sha256'] if p.endswith('/sequence-0.sqlite'))
    archive = next(Path(p) for p in r['source_sha256'] if p.endswith('.tar.gz'))
    assert all(not Path(str(source) + s).exists() for s in ('-journal', '-wal', '-shm'))
    a = sqlite3.connect(source.as_uri() + '?mode=ro&immutable=1', uri=True)
    with tarfile.open(archive, 'r:gz') as t:
        raw = t.extractfile('rank-2/0002/sequence-0.sqlite').read()
    assert hashlib.sha256(raw).hexdigest() == r['off_database_member_sha256']
    b = sqlite3.connect(':memory:'); b.deserialize(raw); del raw
    b.execute('PRAGMA query_only=ON')
    members = [x[0] for x in a.execute('SELECT global_i FROM component_members WHERE component=34 ORDER BY local_i')]
    assert members == r['members'] == [18, 22, 44, 65]
    factors = []
    slots = []
    for i in members:
        ar = a.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p', (i,)).fetchall()
        br = b.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p', (i,)).fetchall()
        assert ar == br
        factors.append([(p if p < 0 else members.index(p), w) for p, w in ar])
        slots.append(a.execute('SELECT source,frame FROM observations WHERE i=?', (i,)).fetchone())
    assert canonical(factors) == canonical(r['factor_rows']) and canonical(slots) == canonical(r['source_slots'])
    by_class = defaultdict(list)
    for assignment in itertools.product(*factors):
        roots = roots_from_edges([p for p, w in assignment])
        if any(slots[i] == slots[j] and roots[i] == roots[j] for i in range(4) for j in range(i)):
            continue
        by_class[roots].append(math.prod(math.exp(w) for p, w in assignment))
    masses = {k: math.fsum(v) for k, v in by_class.items()}
    assert len(masses) == r['legal_identity_classes'] == 10
    total = math.fsum(masses.values())
    assert abs(total - r['partition_mass']) <= 1e-8 + 1e-8 * abs(total)
    original_rows = {side: {i: db.execute('SELECT prediction,audit FROM events WHERE ordinal=?', (i,)).fetchone()
                            for i in (1, 2, 3)} for side, db in (('main', a), ('off', b))}
    s = {side: {i: next(c for c in json.loads(original_rows[side][i][1])['components']
                        if c['component'] == (39 if i == 3 else 34)) for i in (1, 2, 3)}
         for side in ('main', 'off')}
    admitted2 = {k for k in masses if all(any(tuple(k[i] for i in idx) == tuple(v) for v in variants)
                                        for idx, variants in s['off'][2]['historical_support']['clauses'])}
    retained = {decode(b, 34, h) for h in {v['handle'] for v in s['off'][2]['active']} | {s['off'][2]['output_handle']}}
    assert retained == {(0, 1, 0, 3)}
    merged_members = [x[0] for x in b.execute('SELECT global_i FROM component_members WHERE component=39 ORDER BY local_i')]
    rebuilt = []
    for c in s['off'][3]['predecessors']:
        old = next(v for v in json.loads(original_rows['off'][2][1])['components'] if v['component'] == c)
        prior_members = [x[0] for x in b.execute('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (c,))][:old['nodes']]
        indices = [merged_members.index(g) for g in prior_members]
        variants = sorted({tuple(indices[v] for v in decode(b, c, h))
                           for h in {v['handle'] for v in old['active']} | {old['output_handle']}})
        rebuilt.append((indices, variants))
    assert canonical(rebuilt) == canonical(s['off'][3]['historical_support']['clauses'])
    projection = {}
    for side, db in (('main', a), ('off', b)):
        chosen = decode(db, 39, s[side][3]['output_handle'])
        projection[side] = tuple(members.index(merged_members[chosen[merged_members.index(g)]]) for g in members)
        assert list(projection[side]) == r['actual_output_class_projections'][side]['previous_local_roots']
    assert projection == {'main': (0, 1, 0, 0), 'off': (0, 1, 0, 3)}
    max_error = 0.
    for v in r['class_mass_table']:
        k = tuple(v['roots']); mass = masses[k]
        assert v['allowed_during_off_event2'] == (k in admitted2)
        assert v['allowed_at_next_off_boundary'] == (k in retained)
        for expected, actual in ((mass, v['mass']), (math.log(mass), v['log_weight']), (mass / total, v['model_probability'])):
            err = abs(expected - actual)
            assert err <= 1e-8 + 1e-8 * abs(expected)
            max_error = max(max_error, err)
    assert len(admitted2) == r['off_classes_during_event2'] == 7
    assert r['off_predecessor_classes_allowed_at_event3'] == 1
    assert projection['main'] not in retained and projection['main'] in admitted2
    assert original_rows['main'][3][0] == original_rows['off'][3][0]
    assert hashlib.sha256(original_rows['main'][3][0]).hexdigest() == r['current_prediction_sha256']
    for db in (a, b):
        db.close()
    out = {'at': datetime.datetime.now().astimezone().isoformat(),
           'entry_sha256': sha(Path(__file__)), 'report_sha256': sha(REPORT),
           'all_registered_source_bytes_SHA_rechecked': True,
           'four_node_support_independently_enumerated_by_connected_parent_graphs': True,
           'all_predecessor_clauses_at_event3_independently_rebuilt': True,
           'classes_full': 10, 'classes_off_event2': 7, 'classes_off_next_boundary': 1,
           'retained_preclass_model_mass_fraction': masses[(0, 1, 0, 3)] / total,
           'recovered_preclass_model_mass_fraction': masses[(0, 1, 0, 0)] / total,
           'max_absolute_error': max_error, 'ATOL': 1e-8, 'RTOL': 1e-8,
           'actual_event3_output_bytes_equal': True,
           'complete_prestate_equality': False,
           'physical_identity_or_metric_gain_proven': False,
           'full_F_or_A_K_accepted': False,
           'scope': 'Fixed event and four-node predecessor only; no full merged enumeration, GT quality inference or new replay.'}
    with OUT.open('x') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({'output': str(OUT), 'sha256': sha(OUT), **{k: out[k] for k in ('classes_full', 'classes_off_event2', 'classes_off_next_boundary', 'retained_preclass_model_mass_fraction', 'recovered_preclass_model_mass_fraction', 'max_absolute_error')}}))


if __name__ == '__main__':
    main()
