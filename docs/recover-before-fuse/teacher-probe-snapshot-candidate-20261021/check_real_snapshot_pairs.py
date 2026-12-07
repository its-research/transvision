"""Storage-only byte comparison using sealed before/after probe witnesses.

No model forward, search, teacher target or scientific value is recomputed.
The only writable database is a private in-memory reconstruction of stored rows.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import tarfile
import tempfile
import types
from datetime import datetime, timezone

from check_snapshot_storage import method, canonical, CountReads

HERE = Path(__file__).resolve().parent
ARCHIVES = Path('/Volumes/Data/test/recover-before-fuse/teacher3407-sequence-precollection-20261021')
TMP = Path('/Volumes/Data/test/recover-before-fuse/monitor-tmp')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def refs(value):
    if isinstance(value, dict):
        if 'before_sha256' in value and 'after_sha256' in value:
            yield value['before_sha256'], value['after_sha256']
        for child in value.values():
            yield from refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from refs(child)


def insert_prefixes(db, rows):
    db.executemany('INSERT INTO prefixes VALUES(?,?,?,?,?,?,?,?)',
                   ([*r[:6], r[6].encode(), r[7]] for r in rows))


def compare_pair(before, after, old, new):
    n = len(before['prefixes'])
    assert n > 0 and after['prefixes'][:n] == before['prefixes']
    for key in ('sequence_id', 'nodes', 'revision', 'slots', 'factors'):
        assert before[key] == after[key], key
    assert len(after['prefixes']) > n
    db = sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE prefixes(h INTEGER PRIMARY KEY,parent,depth,choice,root,previous_root,jumps,sha);
        CREATE TABLE observations(i INTEGER PRIMARY KEY,source,frame);
        CREATE TABLE potentials(i,p,w);''')
    insert_prefixes(db, before['prefixes'])
    db.executemany('INSERT INTO observations VALUES(?,?,?)',
                   ((i, *row) for i, row in enumerate(before['slots'])))
    db.executemany('INSERT INTO potentials VALUES(?,?,?)',
                   ((i, *row) for i, rows in enumerate(before['factors']) for row in rows))
    db.commit()
    reads = CountReads(db)
    kernel = types.SimpleNamespace(db=reads, sequence_id=before['sequence_id'], n=before['nodes'],
                                   revision=before['revision'], prefix_count=before['prefix_count'],
                                   active=set(before['active']), frontier=set(before['frontier']))
    base = new(None, kernel)
    base_bytes = canonical(base)
    assert base_bytes == canonical(before) == canonical(old(None, kernel))
    db.execute('SAVEPOINT probe')
    insert_prefixes(db, after['prefixes'][n:])
    kernel.prefix_count = after['prefix_count']
    kernel.active, kernel.frontier = set(after['active']), set(after['frontier'])
    reads.rows = 0
    expected = old(None, kernel)
    original_rows = reads.rows
    reads.rows = 0
    actual = new(None, kernel, probe_base=base)
    candidate_rows = reads.rows
    assert canonical(expected) == canonical(actual) == canonical(after)
    assert canonical(base) == base_bytes
    db.execute('ROLLBACK TO probe')
    db.execute('RELEASE probe')
    kernel.prefix_count = before['prefix_count']
    kernel.active, kernel.frontier = set(before['active']), set(before['frontier'])
    assert canonical(old(None, kernel)) == canonical(new(None, kernel)) == base_bytes
    db.close()
    return dict(before_prefixes=n, appended_prefixes=len(after['prefixes'])-n,
                original_rows_read=original_rows, candidate_rows_read=candidate_rows,
                exact_original_stored_after_bytes=True, base_unchanged=True, rollback_exact=True)


def main():
    binding = json.loads((HERE / 'full-runtime-source-binding.json').read_bytes())
    target = 'transvision/models/event_track_v2x/exclusive_teacher_probe_witness.py'
    pin = next(x for x in binding['files'] if x['path'] == target)
    for variant in ('original', 'candidate'):
        assert digest(HERE / ('runtime-' + variant) / target) == pin[variant + '_sha256']
    old, new = [method(HERE / ('runtime-' + v) / target) for v in ('original', 'candidate')]
    codec_path = HERE / 'runtime-original/transvision/models/event_track_v2x/compact_witness_storage.py'
    codec_pin = next(x for x in binding['files'] if x['path'].endswith('/compact_witness_storage.py'))
    assert digest(codec_path) == codec_pin['original_sha256']
    spec = importlib.util.spec_from_file_location('sealed_codec', codec_path)
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    key = 'replay-rank0-sequence0000'
    record = json.loads((ARCHIVES / (key + '-storage')).read_bytes())
    archive = ARCHIVES / key
    assert digest(archive) == record['archive_sha256']
    members = {r['path']: r for r in record['members']}
    dbrow = next(r for r in record['members'] if r['path'].endswith('.sqlite'))
    selected_events = {}
    with tempfile.TemporaryDirectory(prefix='teacher-real-snapshot-', dir=TMP) as tmp:
        assert shutil.disk_usage(tmp).free > dbrow['bytes'] + 1024**3
        database = Path(tmp) / 'private.sqlite'
        with tarfile.open(archive, 'r|gz') as tar:
            for member in tar:
                prefix = record['archive_member_root'] + '/'
                if member.name not in (prefix + 'audit.jsonl', prefix + dbrow['path']):
                    continue
                assert member.isfile()
                relative = member.name[len(prefix):]
                h, size = hashlib.sha256(), 0
                stream = tar.extractfile(member)
                if relative == 'audit.jsonl':
                    for index, line in enumerate(stream):
                        h.update(line); size += len(line)
                        if index in (1, 97, 194):
                            selected_events[index] = sorted(set(refs(json.loads(line))))
                else:
                    with database.open('xb') as out:
                        for block in iter(lambda: stream.read(1024**2), b''):
                            out.write(block); h.update(block); size += len(block)
                assert h.hexdigest() == members[relative]['sha256'] and size == members[relative]['bytes']
        db = sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)
        results = []
        for event, pairs in selected_events.items():
            candidates = []
            for pre, post in pairs:
                if pre != post:
                    size = db.execute('SELECT raw_bytes FROM priority_probe_witnesses WHERE sha=?', (pre,)).fetchone()
                    assert size is not None
                    candidates.append((size[0], pre, post))
            assert candidates, ('no changing probe at selected audit line', event)
            # Largest available before witness at each fixed early/middle/late line.
            size, pre, post = max(candidates)
            before_raw, after_raw = codec.read(db, pre), codec.read(db, post)
            before, after = json.loads(before_raw), json.loads(after_raw)
            result = compare_pair(before, after, old, new)
            result.update(audit_line_zero_based=event, before_sha256=pre, after_sha256=post,
                          before_bytes=len(before_raw), after_bytes=len(after_raw))
            results.append(result)
            print(json.dumps(result), flush=True)
        db.close()
    report = dict(checked_at=datetime.now(timezone.utc).isoformat(), archive_sha256=record['archive_sha256'],
                  database_sha256=dbrow['sha256'], audit_sha256=members['audit.jsonl']['sha256'],
                  full_archive_and_selected_members_SHA_verified=True, comparisons=results,
                  source_binding_sha256=digest(HERE / 'full-runtime-source-binding.json'),
                  scope='Storage-only reconstruction of three actual stored probe transitions, not a new teacher probe execution.',
                  local_environment='macOS; no A100 speed claim', teacher_modified=False,
                  targets_recomputed=False, full_event_parity=False, deployment_ready=False,
                  temporary_extracted_database_removed=True)
    with (HERE / 'real-snapshot-storage-comparison.json').open('x') as out:
        json.dump(report, out, indent=2); out.write('\n')


if __name__ == '__main__':
    main()
