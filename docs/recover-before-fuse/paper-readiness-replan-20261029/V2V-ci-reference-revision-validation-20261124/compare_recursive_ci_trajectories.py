"""Compare the two isolated trajectories of one V2V unit on their Linux worker."""
from collections import Counter
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(body):
    return hashlib.sha256(body).hexdigest()


def compare(a, b, place):
    if type(a) is not type(b):
        raise ValueError(f'{place} has different types')
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f'{place} has different fields')
        for k in a:
            compare(a[k], b[k], f'{place}.{k}')
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f'{place} has different lengths')
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f'{place}[{i}]')
    elif isinstance(a, float):
        if not (math.isfinite(a) and math.isfinite(b) and abs(a-b) <= 1e-8 + 1e-8 * abs(b)):
            raise ValueError(f'{place}: {a!r} and {b!r} differ')
    elif a != b:
        raise ValueError(f'{place}: {str(a)[:100]} and {str(b)[:100]} differ')


def paired(db, sql):
    return zip(db[0].execute(sql), db[1].execute(sql), strict=True)


def compare_rows(db, sql, label):
    total = 0
    for a, b in paired(db, sql):
        if a != b:
            raise ValueError(f'{label} differs at row {total}, key {a[0]}')
        total += 1
    return total


def event_payload(row, chain):
    ordinal, event_id, request, prediction, audit = row
    p, a = json.loads(prediction), json.loads(audit)
    assert canonical(p) == prediction and canonical(a) == audit
    assert p['previous_commit_sha256'] == chain[0] and a['previous_audit_sha256'] == chain[1]
    commit = p.pop('commit_sha256')
    assert sha(canonical(p)) == commit == a['prediction_sha256']
    chain[:] = [commit, sha(audit)]
    assert a['event_id'] == event_id
    del p['previous_commit_sha256'], a['previous_audit_sha256'], a['prediction_sha256']
    return p, a


def compare_events(db, traces, witness_counts, witness_last):
    chains = [['0'*64, '0'*64] for _ in range(2)]
    counts = {'events': 0, 'branches': 0, 'branch_hashes_differing_at_bit_level': 0, 'ci_calls': 0}
    for (a, b), (left, right) in zip(paired(db, 'SELECT ordinal,event_id,request,prediction,audit FROM events ORDER BY ordinal'),
                                      zip(*traces, strict=True), strict=True):
        ordinal = counts['events']
        assert a[:3] == b[:3] and a[0] == ordinal
        documents = []
        for row, trace, chain in zip((a, b), (left, right), chains):
            t = json.loads(trace)
            assert t['committed'] is True and t['event_id'] == row[1] and t['ordinal'] == ordinal
            assert t['prediction_sha256'] == sha(row[3]) and t['audit_sha256'] == sha(row[4])
            pred, audit = event_payload(row, chain)
            assert t['state_updates'] == audit['state_updates']
            documents.append((pred, audit, (t['ci_calls'], t['trigger_calls'])))
        (p, audit, calls), (q, other, reference_calls) = documents
        assert calls == reference_calls
        assert calls[1] == witness_counts[ordinal] and calls[0] >= witness_last.get(ordinal, 0)
        counts['ci_calls'] += calls[0]
        compare(p, q, f'event {ordinal} prediction')
        for left_comp, right_comp in zip(audit['components'], other['components'], strict=True):
            assert left_comp['component'] == right_comp['component']
            for x, y in zip(left_comp['branches'], right_comp['branches'], strict=True):
                assert (x['handle'], x['sha256']) == (y['handle'], y['sha256'])
                sa, sb = x.pop('state_sha256'), y.pop('state_sha256')
                assert len(sa) == len(sb) == 64 and all(c in '0123456789abcdef' for c in sa+sb)
                counts['branches'] += 1
                counts['branch_hashes_differing_at_bit_level'] += int(sa != sb)
        compare(audit, other, f'event {ordinal} audit')
        counts['events'] += 1
    for c, chain in zip(db, chains):
        meta = json.loads(c.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
        assert meta['events'] == counts['events'] and [meta['prediction_sha256'], meta['audit_sha256']] == chain
    return counts


def compare_states(db, table):
    import numpy as np
    prefix = '' if table is None else f'pc{table}_'
    states = nonidentical = 0
    for (a, x), (b, y) in paired(db, f'SELECT h,payload FROM {prefix}states ORDER BY h'):
        assert a == b
        sx, sy = json.loads(x), json.loads(y)
        for s in (sx, sy):
            mean, cov = np.asarray(s['mean']), np.asarray(s['covariance'])
            assert mean.shape == (9,) and cov.shape == (9, 9)
            assert np.isfinite(mean).all() and np.isfinite(cov).all() and np.all(mean[3:6] > 0)
            assert np.allclose(cov, cov.T, atol=1e-8, rtol=1e-8)
            np.linalg.cholesky(cov)
        if x != y:
            compare(sx, sy, f'{prefix}states[{a}]')
            nonidentical += 1
        states += 1
    return states, nonidentical


def compare_finished(unit, left, right, expected):
    folders = [Path(left), Path(right)]
    summaries = [json.loads((f / 'ci-trajectory-summary.json').read_bytes()) for f in folders]
    for f, summary, mode in zip(folders, summaries, ('candidate','independent')):
        assert summary['mode'] == mode and summary['unit'] == unit and summary['full_replay_finished'] is True
        assert summary['committed_events'] == expected['events'] == 221
        for file, key in [('ci-event-counts.jsonl','event_counts_sha256'), ('ci-trigger-witnesses.jsonl.gz','witnesses_sha256')]:
            with (f/file).open('rb') as src:
                assert hashlib.file_digest(src,'sha256').hexdigest() == summary[key]
    assert summaries[0]['ci_calls'] == summaries[1]['ci_calls']
    assert summaries[0]['first_trigger'] == summaries[1]['first_trigger']
    witness_counts, witness_last = Counter(), {}
    first = None
    with gzip.open(folders[0]/'ci-trigger-witnesses.jsonl.gz','rt') as a, gzip.open(folders[1]/'ci-trigger-witnesses.jsonl.gz','rt') as b:
        triggers = 0
        for left_witness, right_witness in zip(a, b, strict=True):
            l, r = json.loads(left_witness), json.loads(right_witness)
            compare(l, r, f'trigger {triggers}')
            ordinal, call = l['ordinal'], l['ci_call']
            assert 0 <= ordinal < 221 and call > witness_last.get(ordinal,0) and ordinal >= max(witness_last, default=0)
            assert l['weight'] == 0.5 and l['event_id'] == f"nominal-10hz:{expected['sequence_id']}:{ordinal:06d}"
            for rec in (l,r):
                for stem in ('left','right','frozen','corrected'):
                    m, S = rec[stem+'_mean'], rec[stem+'_covariance']
                    assert len(m) == 9 and all(math.isfinite(v) for v in m)
                    assert len(S) == 9 and all(len(row) == 9 and all(math.isfinite(v) for v in row) for row in S)
                    assert (min(m[3:6]) <= 0) == (stem == 'frozen')
            if first is None:
                first = dict(ordinal=ordinal, event_id=l['event_id'], ci_call=call)
            witness_counts[ordinal] += 1
            witness_last[ordinal] = call
            triggers += 1
    assert triggers == summaries[0]['trigger_calls'] == summaries[1]['trigger_calls']
    assert triggers > 0 and first == summaries[0]['first_trigger'] and first['ordinal'] <= 47
    paths = [f / 'replay' / 'sequence-0.sqlite' for f in folders]
    for p in paths:
        assert p.is_file() and all(not Path(str(p)+s).exists() for s in ('-wal','-shm','-journal'))
    with closing(sqlite3.connect(paths[0].resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as x, \
         closing(sqlite3.connect(paths[1].resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as y, \
         (folders[0]/'ci-event-counts.jsonl').open() as tx, (folders[1]/'ci-event-counts.jsonl').open() as ty:
        db = (x, y)
        for c in db:
            c.execute('PRAGMA query_only=ON')
            assert c.execute('PRAGMA quick_check').fetchall() == [('ok',)]
        events = compare_events(db, (tx,ty), witness_counts, witness_last)
        assert events['events'] == expected['events'] and events['ci_calls'] == summaries[0]['ci_calls']
        observations = compare_rows(db, 'SELECT i,node_id,source,frame,detection_index,state_us,arrival_us,score,raw,sha FROM observations ORDER BY i', 'observations')
        assert observations == expected['expected_original_factor_rows']
        factors = compare_rows(db, 'SELECT i,p,w FROM potentials ORDER BY i,p', 'factors')
        assert factors >= observations
        compare_rows(db, 'SELECT component,live FROM component_catalog ORDER BY component', 'component catalog')
        components = [c for c, in x.execute('SELECT component FROM component_catalog ORDER BY component')]
        assert components and all(type(c) is int and c > 0 for c in components)
        totals = [compare_states(db, c) for c in [None, *components]]
    return dict(unit=unit, **events, observations=observations, factor_entries=factors,
                corrected_ci_calls=triggers, first_trigger=summaries[0]['first_trigger'],
                retained_states=sum(s for s, _ in totals), retained_states_differing_at_bit_level=sum(d for _, d in totals),
                trace_tolerance_atol=1e-8, trace_tolerance_rtol=1e-8, full_unit_acceptance=False, all81_consistency_proven=False)

