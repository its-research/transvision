"""Read-only finite support audit of the one previously fixed comparable case.

No production imports, replay, learned-model execution, GT matching or new case
selection. Two independent enumerations agree under the original 1e-8 rule.
"""
from collections import defaultdict
from pathlib import Path
import datetime
import hashlib
import itertools
import json
import math
import random
import sqlite3
import tarfile
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
PRIOR = DOC / 'F-fixed3407-witness-executed-off-prefix-20261028'
MAIN = BASE / 'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407/rank2-unpack/rank-2/0002/sequence-0.sqlite'
ARCHIVE = DOC / 'recovery-off-3407-failed-output-readback-20261011/replay-rank2.tar.gz'
ORACLE = BASE / 'source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py'
OUT = HERE / 'fixed0002-event3-exact-support-and-claim-scope.json'
ATOL = RTOL = 1e-8
PINS = {
    PRIOR / 'all17-existing-recovery-prestate-comparability.json': '86867ea12faf4b27e54fe9fc59b0e58d8621637743d1534f479564a4f5601258',
    MAIN: '828631b3188b6ccd2d07c8c4563628b505235397cad75d8d5a82280c73e4a5ab',
    ARCHIVE: 'b9bf0f13279e9d01e6f57185df8bc42a91cdb95d4b6e1c24bb339f921d998bc4',
    ORACLE: '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8',
}


def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(v):
    return hashlib.sha256(canonical(v)).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def close(a, b):
    assert math.isfinite(a) and math.isfinite(b)
    assert abs(a - b) <= ATOL + RTOL * abs(b), (a, b)
    return abs(a - b)


def lse(values):
    values = tuple(values)
    assert values and all(math.isfinite(v) for v in values)
    m = max(values)
    return m + math.log(math.fsum(math.exp(v - m) for v in values))


def class_enumeration(factors, slots):
    """Aggregate parent alternatives at each canonical root transition."""
    states = {(): 0.0}
    for i, row in enumerate(factors):
        next_states = {}
        for roots, weight in states.items():
            forbidden = {roots[j] for j in range(i) if slots[j] == slots[i]}
            groups = defaultdict(list)
            for parent, w in row:
                root = i if parent == -1 else roots[parent]
                if root not in forbidden:
                    groups[root].append(w)
            for root, weights in groups.items():
                key = roots + (root,)
                assert key not in next_states
                next_states[key] = math.fsum([weight, lse(weights)])
        states = next_states
    return states


def parent_enumeration(factors, slots):
    """Enumerate raw parent assignments, then sum their masses by root vector."""
    grouped = defaultdict(list)
    raw_count = legal_count = 0
    for assignment in itertools.product(*factors):
        raw_count += 1
        roots = []
        occupied = set()
        for i, (parent, _) in enumerate(assignment):
            root = i if parent == -1 else roots[parent]
            key = (slots[i], root)
            if key in occupied:
                break
            roots.append(root)
            occupied.add(key)
        else:
            legal_count += 1
            grouped[tuple(roots)].append(math.exp(math.fsum(w for _, w in assignment)))
    return {k: math.fsum(v) for k, v in grouped.items()}, raw_count, legal_count


def supports(roots, clauses):
    # Original restriction compares correlated, direct root identities. It does
    # not replace roots by per-node sets or discard their predecessor identity.
    return all(any(all(roots[i] == v[j] for j, i in enumerate(indices))
                   for v in variants) for indices, variants in clauses)


def controls():
    rng = random.Random(3407)
    for n in range(1, 6):
        for variant in range(5):
            slots = [(i % 2, i // (1 + variant % 3)) for i in range(n)]
            factors = [[(p, rng.uniform(-12, 0)) for p in range(-1, i)] for i in range(n)]
            a = class_enumeration(factors, slots)
            b, _, _ = parent_enumeration(factors, slots)
            assert a.keys() == b.keys()
            for k in a:
                close(math.exp(a[k]), b[k])
    # A correlated clause must reject a vector made from individually admitted
    # roots. A same-source/frame identity conflict must also be rejected.
    clauses = [([0, 1, 2, 3], [[0, 1, 0, 3], [0, 1, 2, 0]])]
    assert supports((0, 1, 0, 3), clauses)
    assert not supports((0, 1, 0, 0), clauses)
    assert (0, 0) not in class_enumeration([ [(-1, 0.)], [(-1, 0.), (0, 0.)] ], [(1, 'a'), (1, 'a')])
    return {'independent_enumeration_fixtures': 25, 'correlated_clause_and_slot_controls': 3}


def rows(db, component):
    members = [r[0] for r in db.execute('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (component,))]
    inverse = {g: i for i, g in enumerate(members)}
    factors, slots = [], []
    for g in members:
        row = [(p if p < 0 else inverse[p], w) for p, w in db.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p', (g,))]
        assert row and row[0][0] == -1
        factors.append(row)
        slots.append(tuple(db.execute('SELECT source,frame FROM observations WHERE i=?', (g,)).fetchone()))
    return members, factors, slots


def path(db, component, h):
    records = []
    while h:
        r = db.execute(f'SELECT h,parent,depth,choice,root,sha FROM pc{component}_prefixes WHERE h=?', (h,)).fetchone()
        assert r and r[1] < h
        records.append(r)
        h = r[1]
    labels = []
    prior = db.execute(f'SELECT sha FROM pc{component}_prefixes WHERE h=0').fetchone()[0]
    for h, parent, depth, choice, root, got in reversed(records):
        i = len(labels)
        assert depth == i + 1 and -1 <= choice < i
        assert root == (i if choice == -1 else labels[choice])
        assert digest([prior, i, choice, root]) == got
        labels.append(root)
        prior = got
    return tuple(labels), prior


def main():
    assert not OUT.exists()
    started, cpu_started = time.monotonic(), time.process_time()
    test_result = controls()
    for p, expected in PINS.items():
        assert not p.is_symlink() and sha(p) == expected, str(p)
    assert all(not Path(str(MAIN) + s).exists() for s in ('-journal', '-wal', '-shm'))
    prior = json.loads((PRIOR / 'all17-existing-recovery-prestate-comparability.json').read_bytes())
    fixed = next(v for v in prior['results'] if v['sequence'] == '0002')
    event = next(v for v in fixed['recovery_events'] if v['ordinal'] == 3)
    assert len(event['original_provenance_records']) == 1
    witness = event['original_provenance_records'][0]
    assert [witness[k] for k in ('previous_component', 'current_component', 'output_handle')] == [34, 39, 53]
    main_db = sqlite3.connect(MAIN.as_uri() + '?mode=ro&immutable=1', uri=True)
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        member = tar.getmember('rank-2/0002/sequence-0.sqlite')
        assert member.isfile()
        raw = tar.extractfile(member).read()
        assert hashlib.sha256(raw).hexdigest() == fixed['off_database_sha256']
        off_db = sqlite3.connect(':memory:')
        off_db.deserialize(raw)
        del raw
        off_db.execute('PRAGMA query_only=ON')
        sealed_audit = tar.extractfile('rank-2/0002/audit.jsonl').read().splitlines()
        sealed_prediction = tar.extractfile('rank-2/0002/predictions.jsonl').read().splitlines()
    databases = {'main': main_db, 'off': off_db}
    audits, predictions = {}, {}
    for side, db in databases.items():
        audits[side], predictions[side] = {}, {}
        for ordinal in range(4):
            row = db.execute('SELECT event_id,prediction,audit FROM events WHERE ordinal=?', (ordinal,)).fetchone()
            bound = fixed['checked_prefix_events'][ordinal]
            assert row[0] == bound['event_id']
            assert hashlib.sha256(row[2]).hexdigest() == bound[f'{side}_audit_sha256']
            if side == 'off':
                assert bytes(row[1]) == sealed_prediction[ordinal] and bytes(row[2]) == sealed_audit[ordinal]
            audits[side][ordinal] = json.loads(row[2])
            predictions[side][ordinal] = bytes(row[1])
        assert all(not audits[side][i]['rescored_rows'] for i in range(4))
    for i in range(4):
        assert audits['main'][i]['factor_rows_sha256'] == audits['off'][i]['factor_rows_sha256']
    for side, db in databases.items():
        assert json.loads(db.execute('SELECT v FROM pc34_meta WHERE k="state"').fetchone()[0])['revision'] == 0
    components = {side: {i: next(v for v in audits[side][i]['components'] if v['component'] == (39 if i == 3 else 34))
                         for i in (1, 2, 3)} for side in databases}
    data = {side: rows(db, 34) for side, db in databases.items()}
    assert data['main'] == data['off']
    members, factors, slots = data['main']
    assert members == [18, 22, 44, 65] and len(factors) == 4
    class_logs = class_enumeration(factors, slots)
    raw_masses, raw_count, legal_count = parent_enumeration(factors, slots)
    assert class_logs.keys() == raw_masses.keys()
    max_error = max(close(math.exp(class_logs[k]), raw_masses[k]) for k in class_logs)
    previous_classes = {}
    for side, db in databases.items():
        s = components[side][2]
        previous_classes[side] = sorted(path(db, 34, r['handle'])[0] for r in s['active'])
        assert s['nodes'] == 4 and s['frontier'][0]['handle'] == 0
        assert [r['sha256'] for r in s['active']] == [path(db, 34, r['handle'])[1] for r in s['active']]
        for r in s['active']:
            roots, _ = path(db, 34, r['handle'])
            max_error = max(max_error, close(class_logs[roots], r['log_weight']))
    assert previous_classes['main'] == previous_classes['off'] == [(0, 1, 0, 3)]
    support2 = components['off'][2]['historical_support']
    assert components['off'][2]['historical_support_sha256'] == digest(support2)
    # Rebuild the event-2 restriction from the actual previous commit, not its
    # printed declaration alone.
    s1 = components['off'][1]
    variants = sorted({path(off_db, 34, h)[0] for h in {r['handle'] for r in s1['active']} | {s1['output_handle']}})
    assert canonical(support2['clauses']) == canonical([(list(range(s1['nodes'])), variants)])
    off_during_event2 = {k for k in class_logs if supports(k, support2['clauses'])}
    admitted_event3 = {}
    projections = {}
    for side, db in databases.items():
        s3 = components[side][3]
        current_members = rows(db, 39)[0]
        indices = [current_members.index(g) for g in members]
        chosen, chosen_sha = path(db, 39, s3['output_handle'])
        assert chosen_sha == s3['output_sha256']
        roots = tuple(members.index(current_members[chosen[i]]) for i in indices)
        assert roots in class_logs
        projections[side] = {'current_local_indices': indices,
                             'current_direct_roots': [chosen[i] for i in indices],
                             'previous_local_roots': roots, 'current_output_class_sha256': chosen_sha}
        if side == 'off':
            support3 = s3['historical_support']
            assert digest(support3) == s3['historical_support_sha256']
            clause = next((idx, vals) for idx, vals in support3['clauses'] if idx == indices)
            expected = [[indices[r] for r in k] for k in previous_classes['off']]
            assert clause[1] == expected
            admitted_event3[side] = {k for k in class_logs if [indices[r] for r in k] in clause[1]}
        else:
            assert s3['complete_raw_support_retained'] and 'historical_support' not in s3
            admitted_event3[side] = set(class_logs)
    recovered = tuple(projections['main']['previous_local_roots'])
    assert recovered == (0, 1, 0, 0) and recovered not in admitted_event3['off']
    assert recovered not in previous_classes['main']
    assert all(predictions['main'][i] == predictions['off'][i] for i in range(4))
    z = math.fsum(raw_masses.values())
    table = [{'roots': k, 'log_weight': class_logs[k], 'mass': raw_masses[k],
              'model_probability': raw_masses[k] / z,
              'allowed_during_off_event2': k in off_during_event2,
              'allowed_at_next_off_boundary': k in admitted_event3['off'],
              'later_main_output_projection': k == recovered} for k in sorted(class_logs)]
    report = {
        'at': datetime.datetime.now().astimezone().isoformat(), 'entry_sha256': sha(Path(__file__)),
        'source_sha256': {str(p): h for p, h in PINS.items()},
        'off_database_member_sha256': fixed['off_database_sha256'],
        'selection': 'The unique normalized prestate-equal member of the already fixed 17-case cohort; no GT or quality selection.',
        'sequence': '0002', 'prior_event': 2, 'event': 3, 'frame_id': '000413',
        'previous_component': 34, 'current_component': 39, 'members': members,
        'source_slots': slots, 'factor_rows': factors, 'ATOL': ATOL, 'RTOL': RTOL,
        'controls': test_result, 'raw_parent_assignments': raw_count, 'legal_parent_assignments': legal_count,
        'legal_identity_classes': len(class_logs), 'off_classes_during_event2': len(off_during_event2),
        'off_predecessor_classes_allowed_at_event3': len(admitted_event3['off']),
        'class_mass_table': table, 'partition_mass': z, 'max_independent_mass_absolute_error': max_error,
        'prior_active_classes_equal': True, 'prior_active_roots': previous_classes['main'],
        'historical_support_at_event2': support2, 'rebuilt_next_boundary_clause': clause,
        'actual_output_class_projections': projections,
        'prior_complete_support_equal': False, 'same_prestate_single_event_intervention_proven': False,
        'past_frontier_class_reentered_current_selected_class': True,
        'main_selected_projection_excluded_by_actual_off_boundary': True,
        'current_emitted_prediction_bytes_equal': True,
        'current_prediction_sha256': hashlib.sha256(predictions['main'][3]).hexdigest(),
        'current_prediction_bytes': len(predictions['main'][3]),
        'physical_identity_quality_gain_proven': False, 'causal_occlusion_evidence': False,
        'complete_F_or_A_K_accepted': False, 'new_model_replay_GT_matching_or_task_modification': False,
        'scope': 'Exact finite frozen-factor support difference for one four-node predecessor. The 35-node merged component is not exhaustively enumerated. Equal emitted predictions preclude a current-output quality gain for this paired event; latent class recovery is retained as a separate algorithmic observation.',
        'wall_seconds': time.monotonic() - started, 'cpu_seconds': time.process_time() - cpu_started,
    }
    for db in databases.values():
        db.close()
    with OUT.open('x') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'output': str(OUT), 'sha256': sha(OUT),
                      'classes': len(class_logs), 'off_during_event2': len(off_during_event2),
                      'off_next_boundary': len(admitted_event3['off']),
                      'emitted_prediction_bytes_equal': True, 'wall_seconds': report['wall_seconds']}))


if __name__ == '__main__':
    main()
