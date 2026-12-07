"""Independently inspect fully downloaded GPU integration archives (no network).

Requires receipt + replay-rank0..3 and all four frozen forward JSONL files.
This checks 24 prefix events only; it cannot qualify the full replay.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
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


def verify(root, plan, manifest):
    assert {'receipt', *(f'replay-rank{i}' for i in range(4))} <= manifest.keys()
    assert all(Path(name).name == name and name not in ('.', '..') for name in manifest)
    for name, row in manifest.items():
        p = root / name
        assert p.is_file() and p.stat().st_size == row['content_size']
        assert digest(p) == row['hash'], name
    receipt = json.loads((root / 'receipt').read_text())
    assert receipt['failure'] is None
    assert receipt['four_GPU_six_event_prefix_integration_completed'] is True
    assert receipt['all_46_sequences_7445_events_completed'] is False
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
    expected = {}
    for i, spec in enumerate(plan['forward_outputs']):
        path = root / f'forward-{i}.jsonl'
        assert path.stat().st_size == spec['bytes'] and digest(path) == spec['sha256']
        for line in path.open():
            row = json.loads(line)
            expected.setdefault(row['sequence_id'], []).append(row)
    summaries = []
    for rank in range(4):
        sequence = sequences[rank::4][0]
        with tempfile.TemporaryDirectory(dir=root, prefix=f'verify-rank{rank}-') as temporary:
            target = Path(temporary)
            with tarfile.open(root / f'replay-rank{rank}') as archive:
                for member in archive.getmembers():
                    path = Path(member.name)
                    assert not path.is_absolute() and '..' not in path.parts
                    assert member.isfile() or member.isdir(), 'links and special files forbidden'
                archive.extractall(target, filter='data')
            dbs = list(target.rglob('*.sqlite'))
            assert len(dbs) == 1 and sequence in dbs[0].parts
            assert not list(target.rglob('*-journal')) and not list(target.rglob('*-wal'))
            db = sqlite3.connect(dbs[0].as_uri() + '?mode=ro', uri=True)
            try:
                assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
                count = db.execute('SELECT count(*) FROM events').fetchone()[0]
                assert count == 6
                event_ids = [row[0] for row in db.execute('SELECT event_id FROM events ORDER BY ordinal')]
                assert event_ids == [event['event_id'] for event in events['events'] if event['sequence_id'] == sequence][:6]
                rows = list(db.execute('SELECT i,node_id,raw FROM observations ORDER BY i'))
                assert rows and len(rows) <= len(expected[sequence])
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
                summaries.append({'rank': rank, 'sequence': sequence, 'events': count,
                                  'factor_rows': len(rows), 'max_absolute_error': max_error})
            finally:
                db.close()
    return {'four_GPU_prefix_factor_parity': True, 'ranks': summaries,
            'atol': 1e-4, 'rtol': 1e-4, 'full_replay_accepted': False,
            'full_scientific_acceptance': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.directory, json.loads(args.plan.read_text()), json.loads(args.manifest.read_text()))
    (args.directory / 'independent-prefix-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
