"""Synthetic controls only; never reads or deletes experiment outputs."""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile

from bounded_rank_transport_candidate import consume_rank
from verify_original_forest_rank_candidate import canonical, sha

HERE = Path(__file__).resolve().parent


def fixture(root, factor, escape=False):
    directory = root / 'rank-0' / '0000'
    directory.mkdir(parents=True)
    event = {'event_id': 'e0', 'deliveries': []}
    plan = {'configuration': {}, 'checkpoint': {'sha256': 'checkpoint'},
            'exclusive_patches': {}, 'source_replacements': {}}
    checkpoint = {'model_sha256': 'model'}
    per_plan = {'configuration': {}, 'fixture': False,
                'model_binding': {'checkpoint_sha256': 'checkpoint', 'model_sha256': 'model'},
                'events_sha256': hashlib.sha256(canonical([event])).hexdigest(),
                'source_sha256': {}}
    (directory / 'plan.json').write_bytes(canonical(per_plan))
    prediction = b'{}'
    audit = canonical({'cache_ingestion': {'new_deliveries': [], 'old_rows_rescored': False},
                       'explicit_residual_partition': True, 'residual_partition_version': 1,
                       'components': []})
    (directory / 'predictions.jsonl').write_bytes(prediction + b'\n')
    (directory / 'audit.jsonl').write_bytes(audit + b'\n')
    raw = canonical({'features': [0] * 142, 'state_us': 0,
                     'node': {'information_us': 0, 'arrival_us': 0}})
    with sqlite3.connect(directory / 'sequence-0.sqlite') as db:
        db.executescript('CREATE TABLE events(ordinal INTEGER,event_id TEXT,prediction BLOB,audit BLOB);'
                         'CREATE TABLE observations(i INTEGER,node_id TEXT,raw BLOB,sha TEXT);'
                         'CREATE TABLE potentials(i INTEGER,p INTEGER,w REAL);')
        db.execute('INSERT INTO events VALUES(0,?,?,?)', ('e0', prediction, audit))
        db.execute('INSERT INTO observations VALUES(0,?,?,?)', ('n0', raw, hashlib.sha256(raw).hexdigest()))
        db.execute('INSERT INTO potentials VALUES(0,-1,?)', (factor,))
    receipt = {'status': 'software_replay_completed', 'completed_events': 1,
               'files': {n: sha(directory / n) for n in ('predictions.jsonl', 'audit.jsonl')},
               'databases': {'0000': {'path': 'sequence-0.sqlite',
                                      'sha256': sha(directory / 'sequence-0.sqlite')}}}
    if escape:
        receipt['databases']['0000']['path'] = '../../../outside.sqlite'
    (directory / 'receipt.json').write_bytes(canonical(receipt))
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as tar:
        tar.add(directory, arcname='rank-0/0000')
    return archive.getvalue(), dict(rank=0, world=1, plan=plan, checkpoint=checkpoint,
        expected={'0000': [{'row': 0, 'node_id': 'n0', 'context_indices': [0], 'logits': [0]}]},
        events={'origin_us_by_sequence': {'0000': 0}}, groups={'0000': [event]}, method='rbf')


def main():
    extractor = HERE.parent / 'teacher-storage-candidate-20261014' / 'stream_archive.py'
    verifier = HERE / 'verify_original_forest_rank_candidate.py'
    controls = []
    with tempfile.TemporaryDirectory(prefix='rbf-rank-controls-') as temporary:
        root = Path(temporary).resolve()
        for name, factor in [('valid', 0.0), ('bad-factor', 0.01), ('escaping-receipt', 0.0)]:
            raw, inputs = fixture(root / (name + '-source'), factor,
                                  escape=name == 'escaping-receipt')
            dest = root / (name + '-scratch')
            report = root / (name + '-receipt.json')
            try:
                result = consume_rank(io.BytesIO(raw), dest, archive_bytes=len(raw),
                    archive_sha256=hashlib.sha256(raw).hexdigest(), max_unpacked_bytes=1024**2,
                    max_members=20, free_reserve_bytes=0, extractor_path=extractor,
                    extractor_sha256=sha(extractor), verifier_path=verifier,
                    verifier_sha256=sha(verifier), report_path=report, **inputs)
            except AssertionError:
                assert name == 'bad-factor' and dest.exists() and not report.exists()
                controls.append('bad factor with valid archive SHA preserved without release')
            except ValueError as exc:
                assert name == 'escaping-receipt' and str(exc) == 'receipt reference escapes verified sequence members'
                assert dest.exists() and not report.exists()
                controls.append('escaping receipt rejected before verifier and cleanup')
            else:
                assert name == 'valid' and result.exists() and report.exists() and not dest.exists()
                receipt = json.loads(report.read_text())
                released = json.loads(result.read_text())
                assert released['verification_receipt_sha256'] == sha(report)
                assert released['archive_sha256'] == hashlib.sha256(raw).hexdigest()
                assert receipt['storage']['persistent_compressed_cache_bytes'] == 0
                assert receipt['verification']['sequences'][0]['nodes'] == 1
                controls.append('transport readback verifier durable receipt and scratch release')
    print(json.dumps({'controls': controls, 'synthetic_only': True,
                      'transport_sha256': sha(HERE / 'bounded_rank_transport_candidate.py'),
                      'verifier_sha256': sha(verifier), 'scientific_acceptance': False}))


if __name__ == '__main__':
    main()
