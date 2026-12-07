"""Fail-closed byte/SQL parity for the two isolated teacher comparison outputs.

The only audit differences allowed are the top-level measured encoding time and
the audit-chain hash that incorporates that time. Each original chain is checked
before comparison. Targets, decisions, factors and all other audit fields remain
exact. This does not replace independent teacher target recomputation.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def audit_semantics(raw, previous):
    value = json.loads(raw)
    assert canonical(value) == raw, 'noncanonical audit bytes'
    assert value['previous_audit_sha256'] == previous, 'broken original audit chain'
    measured = value['raw_probe_witness_encoding_seconds']
    assert type(measured) in (int, float) and math.isfinite(measured) and measured >= 0
    semantic = dict(value)
    del semantic['previous_audit_sha256']
    del semantic['raw_probe_witness_encoding_seconds']
    return canonical(semantic), hashlib.sha256(raw).hexdigest(), measured


def compare_audits(left, right):
    previous = ['0' * 64, '0' * 64]
    count = 0
    times = []
    sentinel = object()
    for a, b in itertools.zip_longest(left, right, fillvalue=sentinel):
        assert a is not sentinel and b is not sentinel, 'audit event count differs'
        values = [audit_semantics(raw, prev) for raw, prev in zip((a, b), previous)]
        assert values[0][0] == values[1][0], f'audit semantic mismatch at event {count}'
        previous = [v[1] for v in values]
        times.append([v[2] for v in values])
        count += 1
    assert count > 0
    return dict(events=count, final_audit_sha256=previous, encoding_seconds_by_event=times)


def quoted(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def compare_databases(left, right, final_audit_sha):
    for db in (left, right):
        db.execute('PRAGMA query_only=ON')
        assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
    schema = list(left.execute("SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name"))
    assert schema == list(right.execute("SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name"))
    counts = {}
    sentinel = object()
    for _, table, _, _ in (r for r in schema if r[0] == 'table'):
        columns = [r[1] for r in left.execute('PRAGMA table_info(' + quoted(table) + ')')]
        assert columns
        sql = 'SELECT * FROM ' + quoted(table) + ' ORDER BY ' + ','.join(quoted(c) for c in columns)
        n = 0
        for a, b in itertools.zip_longest(left.execute(sql), right.execute(sql), fillvalue=sentinel):
            assert a is not sentinel and b is not sentinel, 'table count differs: ' + table
            if table == 'events':
                assert columns == ['ordinal', 'event_id', 'request', 'prediction', 'audit']
                assert a[:4] == b[:4], 'event input or prediction differs'
                # Full audit streams and chains are checked separately below.
            elif table == 'meta' and a[0] == b[0] == 'state':
                assert columns == ['k', 'v']
                values = [json.loads(row[1]) for row in (a, b)]
                for value, expected in zip(values, final_audit_sha):
                    assert value.pop('audit_sha256') == expected
                assert canonical(values[0]) == canonical(values[1]), 'terminal state differs'
            else:
                assert a == b, 'SQL row differs: ' + table
            n += 1
        counts[table] = n
    assert counts['events'] > 0 and counts['priority_probe_witnesses'] > 0
    return counts


def read_side(root, variant, frozen):
    receipt = json.loads((root / 'receipt.json').read_text())
    assert receipt['status'] == 'software_replay_completed' and receipt['fixture'] is False
    for name, expected in receipt['files'].items():
        assert Path(name).name == name and sha(root / name) == expected
    plan = json.loads((root / 'plan.json').read_text())
    expected_sources = {r['path']: r[variant + '_sha256'] for r in frozen['files']}
    source_names = {name for name in expected_sources if name.startswith('transvision/models/event_track_v2x/') and name.endswith('.py')}
    source_names.add('tools/event_track_v2x/persistent_mht_tracking.py')
    assert plan['source_sha256'] == {name: expected_sources[name] for name in source_names}
    assert plan['fixture'] is False and len(plan['expected_sequences']) == 1
    assert receipt['completed_events'] == plan['expected_events'] > 0
    assert receipt['completed_sequences'] == plan['expected_sequences']
    assert set(receipt['databases']) == set(plan['expected_sequences'])
    db_record = receipt['databases'][plan['expected_sequences'][0]]
    assert Path(db_record['path']).name == db_record['path']
    db_path = root / db_record['path']
    assert sha(db_path) == db_record['sha256']
    measure = json.loads((root / 'comparison-side-measurement.json').read_text())
    assert measure['variant'] == variant
    assert measure['receipt_sha256'] == sha(root / 'receipt.json')
    assert measure['source_binding_sha256'] == sha(HERE / 'full-runtime-source-binding.json')
    for key in ('wall_seconds', 'CPU_seconds', 'peak_RSS_KiB'):
        assert type(measure[key]) in (int, float) and math.isfinite(measure[key]) and measure[key] >= 0
    return plan, receipt, measure, db_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    assert args.original.resolve() != args.candidate.resolve() and not args.report.exists()
    frozen = json.loads((HERE / 'full-runtime-source-binding.json').read_text())
    sides = [read_side(root, variant, frozen) for root, variant in
             ((args.original, 'original'), (args.candidate, 'candidate'))]
    plans = [dict(side[0]) for side in sides]
    for plan in plans:
        del plan['source_sha256']
    assert canonical(plans[0]) == canonical(plans[1]), 'input/model/configuration/event prefix differs'
    for field in ('sequence', 'event_count', 'gpu_uuid', 'torch', 'CUDA', 'python', 'plan_sha256'):
        assert sides[0][2][field] == sides[1][2][field], 'measurement context differs: ' + field
    assert sides[0][2]['event_count'] == plans[0]['expected_events']
    assert sides[0][2]['sequence'] == plans[0]['expected_sequences'][0]
    assert sha(args.original / 'predictions.jsonl') == sha(args.candidate / 'predictions.jsonl')
    with (args.original / 'audit.jsonl').open('rb') as left, (args.candidate / 'audit.jsonl').open('rb') as right:
        audits = compare_audits((line.removesuffix(b'\n') for line in left),
                                (line.removesuffix(b'\n') for line in right))
    assert audits['events'] == plans[0]['expected_events']
    target_rows = 0
    last_audit = None
    with (args.original / 'audit.jsonl').open('rb') as stream:
        for line in stream:
            last_audit = json.loads(line)
            for step in last_audit['allocation_trace']:
                for proposal in step['allocation_training']['candidates']:
                    assert math.isfinite(proposal['target'])
                    assert 'before_sha256' in proposal['probe_witness']
                    assert 'after_sha256' in proposal['probe_witness']
                    target_rows += 1
    assert target_rows > 0 and last_audit['teacher_probe_executions'] > 0, 'comparison did not exercise teacher probes'
    dbs = [sqlite3.connect(side[3].resolve().as_uri() + '?mode=ro&immutable=1', uri=True) for side in sides]
    try:
        counts = compare_databases(*dbs, audits['final_audit_sha256'])
        assert counts['events'] == audits['events']
        for root, db in zip((args.original, args.candidate), dbs):
            with (root / 'audit.jsonl').open('rb') as audit_file, (root / 'predictions.jsonl').open('rb') as pred_file:
                sentinel = object()
                for row, audit, pred in itertools.zip_longest(db.execute('SELECT audit,prediction FROM events ORDER BY ordinal'), audit_file, pred_file, fillvalue=sentinel):
                    assert row is not sentinel and audit is not sentinel and pred is not sentinel
                    assert bytes(row[0]) + b'\n' == audit and bytes(row[1]) + b'\n' == pred
        reader_path = HERE / 'runtime-original/transvision/models/event_track_v2x/compact_witness_storage.py'
        expected = next(r['original_sha256'] for r in frozen['files'] if r['path'].endswith('/compact_witness_storage.py'))
        assert sha(reader_path) == expected
        spec = importlib.util.spec_from_file_location('sealed_witness_reader', reader_path)
        reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        for witness_sha, in dbs[0].execute('SELECT sha FROM priority_probe_witnesses ORDER BY sha'):
            assert reader.read(dbs[0], witness_sha) == reader.read(dbs[1], witness_sha)
    finally:
        for db in dbs:
            db.close()
    report = dict(scope='paired frozen teacher real event prefix; not full46 teacher acceptance',
                  input_plan=plans[0], events=audits['events'], table_rows=counts,
                  teacher_target_rows_compared=target_rows,
                  predictions_exact=True, audit_targets_actions_factors_exact=True,
                  witnesses_fully_decoded_bytes_and_SHA_equal=True,
                  audit_chain_validated_separately=True,
                  allowed_audit_differences=['raw_probe_witness_encoding_seconds', 'previous_audit_sha256'],
                  measurements=[side[2] for side in sides],
                  prefix_parity_passed=True, independent_target_recomputation_passed=False,
                  full_teacher_acceptance=False, deployment_ready=False)
    with args.report.open('x') as out:
        json.dump(report, out, indent=2)
        out.write('\n')
    print(json.dumps({'events': report['events'], 'prefix_parity_passed': True, 'full_teacher_acceptance': False}))


if __name__ == '__main__':
    main()
