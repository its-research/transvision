"""Measure two unchanged storage-summary queries on a sealed read-only DB copy.

No model, replay, labels, targets, or independent numerical oracle is run.
The original archive is retained; only this script's private temp directory is removed.
"""
import datetime
import hashlib
import json
import shutil
import sqlite3
import statistics
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVES = Path('/Volumes/Data/test/recover-before-fuse/teacher3407-sequence-precollection-20261021')
TMP = Path('/Volumes/Data/test/recover-before-fuse/monitor-tmp')
KEY = 'replay-rank0-sequence0000'
QUERIES = {
    'witness_summary': 'SELECT count(*),coalesce(sum(raw_bytes),0),coalesce(sum(length(payload)),0) FROM priority_probe_witnesses',
    'chunk_summary': 'SELECT count(*),coalesce(sum(length(payload)),0) FROM priority_witness_chunks',
}


def main():
    record = json.loads((ARCHIVES / (KEY + '-storage')).read_text())
    row = next(x for x in record['members'] if x['path'].endswith('.sqlite'))
    with tempfile.TemporaryDirectory(prefix='teacher-summary-readonly-', dir=TMP) as temp:
        assert shutil.disk_usage(temp).free > row['bytes'] + 1024**3
        path = Path(temp) / 'sequence.sqlite'
        found = False
        started = time.perf_counter()
        with tarfile.open(ARCHIVES / KEY, 'r|gz') as archive:
            for member in archive:
                if member.name != record['archive_member_root'] + '/' + row['path']:
                    continue
                assert member.isfile() and member.size == row['bytes'] and not found
                found = True
                h = hashlib.sha256()
                size = 0
                with archive.extractfile(member) as source, path.open('xb') as output:
                    for data in iter(lambda: source.read(1024**2), b''):
                        h.update(data)
                        size += len(data)
                        output.write(data)
                assert size == row['bytes'] and h.hexdigest() == row['sha256']
        assert found
        extraction = time.perf_counter() - started
        print(json.dumps({'stage': 'full_SQLite_member_SHA_verified', 'bytes': row['bytes']}), flush=True)
        db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
        db.execute('PRAGMA query_only=ON')
        results = {}
        for name, query in QUERIES.items():
            plan = list(db.execute('EXPLAIN QUERY PLAN ' + query))
            samples = []
            expected = None
            for repetition in range(3):
                wall, cpu = time.perf_counter(), time.process_time()
                result = list(db.execute(query))
                elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
                if expected is None:
                    expected = result
                assert result == expected
                samples.append({'repetition': repetition, 'wall_seconds': elapsed, 'CPU_seconds': cpu_elapsed})
            results[name] = {'SQL': query, 'query_plan': plan, 'result': expected,
                             'samples': samples, 'median_wall_seconds': statistics.median(x['wall_seconds'] for x in samples)}
        db.close()
    report = {
        'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'archive_path': str(ARCHIVES / KEY), 'database_member': row,
        'full_SQLite_member_SHA_verified': True,
        'extraction_seconds': extraction, 'queries': results,
        'CPU_environment': 'local macOS SQLite read-only storage query measurement',
        'sqlite_version': sqlite3.sqlite_version,
        'cache_state': 'not controlled; extraction warms OS cache; no cold-cache claim',
        'scope': 'terminal sequence0000 database only; not A100 performance, not full event bottleneck attribution',
        'queries_per_event_established': False,
        'teacher_modified': False, 'scientific_acceptance': False,
    }
    out = HERE / 'summary-query-cost.json'
    with out.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
