"""Synthetic storage/comparison controls only; no model or target recomputation."""
import copy
import hashlib
import json
import sqlite3
from pathlib import Path

from compare_event_outputs import canonical, compare_audits, compare_databases

HERE = Path(__file__).resolve().parent


def stream(target=0.125, timing=1.0, extra=None):
    previous = '0' * 64
    rows = []
    for i in range(2):
        value = dict(event_id=str(i), previous_audit_sha256=previous,
                     raw_probe_witness_encoding_seconds=timing + i,
                     allocation_trace=[{'allocation_training': {'candidates': [{'target': target}]}}],
                     action={'handle': i}, factors=[[0, -0.5]])
        value.update(extra or {})
        raw = canonical(value)
        rows.append(raw)
        previous = hashlib.sha256(raw).hexdigest()
    return rows


def rejected(fn):
    try:
        fn()
    except (AssertionError, ValueError, KeyError):
        return
    raise AssertionError('invalid comparison was accepted')


def database(final_hash):
    db = sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE events(ordinal INTEGER PRIMARY KEY,event_id,request,prediction,audit);
        CREATE TABLE meta(k TEXT PRIMARY KEY,v BLOB);
        CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes,payload);
        CREATE TABLE factors(i INTEGER PRIMARY KEY,w REAL);''')
    db.execute('INSERT INTO events VALUES(0,?,?,?,?)', ('event', 'request', b'prediction', b'audit'))
    db.execute('INSERT INTO meta VALUES(?,?)', ('state', canonical(dict(n=2, audit_sha256=final_hash))))
    db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)', ('fixture', 3, b'raw'))
    db.execute('INSERT INTO factors VALUES(0,0.125)')
    db.commit()
    return db


def main():
    checks = []
    original, candidate = stream(), stream(timing=5.0)
    result = compare_audits(original, candidate)
    assert result['events'] == 2
    checks.append('measured_encoding_time_may_differ_with_both_chains_valid')
    rejected(lambda: compare_audits(original, stream(target=0.125000000001)))
    checks.append('target_difference_not_hidden_by_tolerance_or_timing_filter')
    rejected(lambda: compare_audits(original, stream(extra={'other_seconds': 3})))
    checks.append('unlisted_timing_like_field_not_ignored')
    altered = json.loads(candidate[1]); altered['action']['handle'] = 999
    rejected(lambda: compare_audits(original, [candidate[0], canonical(altered)]))
    checks.append('changed_action_rejected')
    altered = json.loads(candidate[1]); altered['previous_audit_sha256'] = '0' * 64
    rejected(lambda: compare_audits(original, [candidate[0], canonical(altered)]))
    checks.append('broken_original_audit_chain_rejected')
    rejected(lambda: compare_audits(original, candidate[:1]))
    checks.append('missing_event_rejected')
    altered = json.loads(candidate[0]); altered['raw_probe_witness_encoding_seconds'] = -1
    rejected(lambda: compare_audits(original, [canonical(altered), candidate[1]]))
    checks.append('negative_timing_rejected')
    hashes = result['final_audit_sha256']
    left, right = database(hashes[0]), database(hashes[1])
    try:
        assert compare_databases(left, right, hashes)['factors'] == 1
        checks.append('terminal_audit_hash_checked_before_state_comparison')
        rejected(lambda: compare_databases(left, right, ['wrong', hashes[1]]))
        checks.append('incorrect_terminal_audit_hash_rejected')
        right.execute('PRAGMA query_only=OFF')
        right.execute('UPDATE factors SET w=0.125000000001'); right.commit()
        rejected(lambda: compare_databases(left, right, hashes))
        checks.append('SQL_factor_difference_rejected')
        right.execute('PRAGMA query_only=OFF')
        right.execute('UPDATE factors SET w=0.125')
        right.execute('DELETE FROM priority_probe_witnesses'); right.commit()
        rejected(lambda: compare_databases(left, right, hashes))
        checks.append('missing_witness_rejected')
    finally:
        left.close(); right.close()
    output = dict(checks=checks, passed=len(checks),
                  comparator_sha256=hashlib.sha256((HERE / 'compare_event_outputs.py').read_bytes()).hexdigest(),
                  scope='synthetic comparison/storage controls; no scientific execution',
                  real_event_comparison_executed=False, teacher_modified=False)
    with (HERE / 'output-comparator-controls.json').open('x') as stream_out:
        json.dump(output, stream_out, indent=2)
        stream_out.write('\n')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
