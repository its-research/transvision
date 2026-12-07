"""Synthetic regressions for complete factor coverage and event ordinals."""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile

from check_bounded_rank_pipeline import fixture
from bounded_rank_transport_candidate import consume_rank
from verify_original_forest_rank_candidate import verify_rank, sha, canonical

HERE = Path(__file__).resolve().parent


def main():
    results = []
    with tempfile.TemporaryDirectory(prefix='rbf-rank-v2-') as tmp:
        root = Path(tmp).resolve()
        for case in ('valid', 'orphan-factor', 'null-factor-index', 'event-ordinal-gap'):
            source = root / case
            _, inputs = fixture(source, 0.0)
            directory = source / 'rank-0/0000'
            database = directory / 'sequence-0.sqlite'
            with sqlite3.connect(database) as db:
                if case == 'orphan-factor':
                    db.execute('INSERT INTO potentials VALUES(99,-1,0)')
                elif case == 'null-factor-index':
                    db.execute('INSERT INTO potentials VALUES(NULL,-1,0)')
                elif case == 'event-ordinal-gap':
                    db.execute('UPDATE events SET ordinal=7')
            receipt = json.loads((directory / 'receipt.json').read_bytes())
            receipt['databases']['0000']['sha256'] = sha(database)
            (directory / 'receipt.json').write_bytes(canonical(receipt))
            # Reproduce the old false pass with internally consistent byte hashes.
            verify_rank(source, **inputs)
            archive = io.BytesIO()
            with tarfile.open(fileobj=archive, mode='w:gz') as tar:
                tar.add(directory, arcname='rank-0/0000')
            raw = archive.getvalue()
            scratch, report = root / (case + '-scratch'), root / (case + '.json')
            verifier = HERE / 'verify_original_forest_rank_v2_candidate.py'
            extractor = HERE.parent / 'teacher-storage-candidate-20261014/stream_archive.py'
            try:
                consume_rank(io.BytesIO(raw), scratch, archive_bytes=len(raw),
                    archive_sha256=hashlib.sha256(raw).hexdigest(),
                    max_unpacked_bytes=1024**2, max_members=20, free_reserve_bytes=0,
                    extractor_path=extractor, extractor_sha256=sha(extractor),
                    verifier_path=verifier, verifier_sha256=sha(verifier),
                    report_path=report, **inputs)
            except AssertionError:
                assert case != 'valid'
                assert scratch.exists() and not report.exists()
                assert not report.with_name(report.name + '.released.json').exists()
                results.append({'case': case, 'old_false_pass_reproduced': True,
                                'v2_rejected_and_scratch_preserved': True})
            else:
                assert case == 'valid' and report.exists() and not scratch.exists()
                results.append({'case': case, 'v2_valid_pipeline_passed': True})
    print(json.dumps({'controls': results, 'verifier_sha256': sha(verifier),
                     'scientific_acceptance': False, 'real_archive_processed': False}))


if __name__ == '__main__':
    main()
