"""Independently inspect fully downloaded full replay archives (no network).

Requires receipt + replay-rank0..3 and all four frozen forward JSONL files.
Checks all 46 sequences and 7445 ordered events and every admitted factor row.
This is factor parity only, not forest/state/metrics or full scientific acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import shutil
import tarfile
import tempfile
import uuid
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_members(members):
    """Reject ambiguous archive paths before extracting any evidence."""
    seen = set()
    for member in members:
        path = Path(member.name)
        assert not path.is_absolute() and '..' not in path.parts
        assert member.isfile() or member.isdir(), 'links and special files forbidden'
        normalized = str(path)
        assert normalized not in seen, 'duplicate archive path'
        seen.add(normalized)


def verify(root, plan, manifest):
    root = root.resolve()
    assert root.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')), 'verification scratch must remain on external disk'
    assert {'receipt', *(f'replay-rank{i}' for i in range(4))} <= manifest.keys()
    assert all(Path(name).name == name and name not in ('.', '..') for name in manifest)
    for name, row in manifest.items():
        p = root / name
        assert p.is_file() and p.stat().st_size == row['content_size']
        assert digest(p) == row['hash'], name
    receipt = json.loads((root / 'receipt').read_text())
    assert receipt['task_id'] == '03225babc6c34e45b56f202190ddfcb0'
    assert receipt['failure'] is None
    assert receipt['all_46_sequences_7445_events_completed'] is True
    for field in ('bootstrap_sha256', 'source', 'events', 'forward_outputs', 'source_replacements', 'exclusive_patches', 'scoring_atol', 'scoring_rtol'):
        assert receipt['plan'][field] == plan[field], field
    assert receipt['plan']['configuration'] == plan['configuration']
    assert receipt['plan']['checkpoint'] == plan['checkpoint']
    assert receipt['plan']['threaded_optimization'] == plan['threaded_optimization']
    assert len(receipt['ranks']) == 4
    assert {r['rank'] for r in receipt['ranks']} == set(range(4))
    def gpu_uuid(value):
        return uuid.UUID(value.removeprefix('GPU-'))
    assert {gpu_uuid(r['gpu_uuid']) for r in receipt['ranks']} == {gpu_uuid(value) for value in plan['threaded_optimization']['expected_GPU_UUIDs']}
    assert all(r['capability'] == [8, 0] and 'sm_80' in r['native_architectures'] for r in receipt['ranks'])
    assert all(r['TF32_matmul'] is False and r['TF32_cudnn'] is False for r in receipt['ranks'])
    events = json.loads((root / 'events.json').read_text())
    assert digest(root / 'events.json') == plan['events']['sha256']
    sequences = sorted(events['origin_us_by_sequence'])
    assert len(sequences) == 46 and len(events['events']) == 7445
    assert len({e['event_id'] for e in events['events']}) == 7445
    expected = {}
    for i, spec in enumerate(plan['forward_outputs']):
        path = root / f'forward-{i}.jsonl'
        assert path.stat().st_size == spec['bytes'] and digest(path) == spec['sha256']
        for line in path.open():
            row = json.loads(line)
            expected.setdefault(row['sequence_id'], []).append(row)
    summaries = []
    for rank in range(4):
        with tempfile.TemporaryDirectory(dir=root, prefix=f'verify-rank{rank}-') as temporary:
            target = Path(temporary)
            with tarfile.open(root / f'replay-rank{rank}') as archive:
                members = archive.getmembers()
                validate_members(members)
                required = sum(member.size for member in members if member.isfile())
                assert shutil.disk_usage(target).free > required + 8 * 1024**3, 'insufficient external disk space for rank extraction'
                archive.extractall(target, filter='data')
            dbs = list(target.rglob('*.sqlite'))
            assigned = sequences[rank::4]
            assert len(dbs) == len(assigned)
            assert {db.parent.name for db in dbs} == set(assigned)
            assert not list(target.rglob('*-journal')) and not list(target.rglob('*-wal'))
            assert not list(target.rglob('*-shm'))
            for database in sorted(dbs):
                sequence = database.parent.name
                database_sha256 = digest(database)
                db = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
                try:
                    assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
                    count = db.execute('SELECT count(*) FROM events').fetchone()[0]
                    assert count == len([e for e in events['events'] if e['sequence_id'] == sequence])
                    event_ids = [row[0] for row in db.execute('SELECT event_id FROM events ORDER BY ordinal')]
                    assert event_ids == [event['event_id'] for event in events['events'] if event['sequence_id'] == sequence]
                    rows = list(db.execute('SELECT i,node_id,raw FROM observations ORDER BY i'))
                    assert rows and len(rows) == len(expected[sequence])
                    assert db.execute(
                        'SELECT count(*) FROM potentials p LEFT JOIN observations o ON p.i=o.i WHERE o.i IS NULL'
                    ).fetchone()[0] == 0
                    max_error = 0.0
                    for position, (index, node_id, raw) in enumerate(rows):
                        reference = expected[sequence][position]
                        assert index == position == reference['row'] and node_id == reference['node_id']
                        observation = json.loads(raw)
                        assert observation['features'][141] == (observation['state_us'] - events['origin_us_by_sequence'][sequence]) / 1e8
                        values = db.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p', (index,)).fetchall()
                        assert [x[0] for x in values] == [-1] + reference['context_indices'][:-1]
                        logits = np.asarray(reference['logits'], dtype=np.float64)
                        normalized = logits - np.logaddexp.reduce(logits)
                        actual = np.asarray([x[1] for x in values], dtype=np.float64)
                        assert actual.shape == normalized.shape and actual.size
                        assert np.isfinite(actual).all() and np.isfinite(normalized).all()
                        assert np.allclose(actual, normalized, atol=1e-4, rtol=1e-4)
                        max_error = max(max_error, float(np.max(np.abs(actual - normalized))))
                    assert digest(database) == database_sha256, 'database changed during factor verification'
                    summaries.append({'rank': rank, 'sequence': sequence, 'events': count,
                                      'database_sha256': database_sha256,
                                      'database_bytes': database.stat().st_size,
                                      'archive_sha256': manifest[f'replay-rank{rank}']['hash'],
                                      'factor_rows': len(rows), 'max_absolute_error': max_error})
                finally:
                    db.close()
    assert len(summaries) == 46 and sum(r['events'] for r in summaries) == 7445
    assert {r['sequence'] for r in summaries} == set(sequences)
    plan_sha256 = hashlib.sha256(json.dumps(
        plan, sort_keys=True, separators=(',', ':'), allow_nan=False,
    ).encode()).hexdigest()
    return {'task_id': receipt['task_id'], 'world_size': 4,
            'plan_sha256': plan_sha256, 'checkpoint': plan['checkpoint'],
            'verifier_sha256': digest(Path(__file__)),
            'full_46_sequence_factor_parity': True, 'sequences': summaries,
            'atol': 1e-4, 'rtol': 1e-4, 'full_replay_accepted': False,
            'full_scientific_acceptance': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.directory, json.loads(args.plan.read_text()), json.loads(args.manifest.read_text()))
    (args.directory / 'independent-full-factor-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
