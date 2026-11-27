"""Pure provenance checks shared by the single failed-transaction diagnostic."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path, PurePosixPath
import sqlite3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ino) ==
            (after.st_size, after.st_mtime_ns, after.st_ino), 'file changed while hashing')
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def record(path):
    path = Path(path)
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def verify(path, expected):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'not a regular source file: ' + str(path))
    require(path.stat().st_size == expected['bytes'] and sha(path) == expected['sha256'],
            'source identity differs: ' + str(path))


def relative_file(root, name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and p.parts and '..' not in p.parts and '.' not in p.parts,
            'unsafe relative source path')
    root = Path(root).resolve()
    target = root.joinpath(*p.parts)
    require(target.resolve().is_relative_to(root) and not target.is_symlink(), 'source escapes root')
    return target


def selected_event(lines, unit, ordinal):
    require(type(ordinal) is int and 0 <= ordinal < unit['events'], 'invalid event ordinal')
    raw = b''.join(lines)
    require(hashlib.sha256(raw).hexdigest() == unit['full_schedule_sha256'], 'full schedule differs')
    events = [json.loads(line) for line in lines]
    require(len(events) == 1993, 'full nominal schedule must be admitted')
    selected = [i for i, event in enumerate(events) if event['sequence_id'] == unit['sequence_id']]
    require(selected == unit['event_indices'] and len(selected) == unit['events'], 'partition differs')
    require(hashlib.sha256(b''.join(lines[i] for i in selected)).hexdigest() ==
            unit['partition_original_bytes_sha256'], 'original partition bytes differ')
    event = events[selected[ordinal]]
    require(set(event) == {'sequence_id', 'frame_id', 'reference_us', 'decision_us', 'event_id', 'deliveries'},
            'unexpected event fields')
    return events, event


def database_head(path):
    path = Path(path).resolve()
    require(not any(Path(str(path) + suffix).exists() for suffix in ('-journal', '-wal', '-shm')),
            'unsealed database companion exists')
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        count = db.execute('SELECT count(*) FROM events').fetchone()[0]
        row = db.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal DESC LIMIT 1').fetchone()
        require(row is not None, 'no committed head')
        return dict(meta=meta, committed_events=count, last_ordinal=row[0], last_event_id=row[1],
                    prediction_bytes_sha256=hashlib.sha256(row[2]).hexdigest(),
                    audit_bytes_sha256=hashlib.sha256(row[3]).hexdigest())


def verify_authorization(grant, contract_sha):
    require(grant.get('human_approved') is True and grant.get('contract_sha256') == contract_sha,
            'specific single-transaction human authorization missing')
    require(grant.get('unit_index') == 5 and grant.get('event_ordinal') == 272
            and grant.get('maximum_event_calls') == 1 and grant.get('automatic_retry') is False,
            'authorization scope differs')
    require(isinstance(grant.get('human_response'), str) and bool(grant['human_response'].strip()),
            'human response provenance missing')


def verify_trace(rows, event_id):
    require(rows and [row['ordinal'] for row in rows] == list(range(len(rows))), 'trace incomplete')
    require(rows[0]['phase'] == 'observer:installed' and rows[-1]['phase'] == 'observer:exit',
            'observer lifecycle incomplete')
    require(not rows[-1]['extra']['observation_errors'], 'observer reported errors')
    require(sum(row['phase'] == 'step:before' for row in rows) == 1, 'not exactly one tracker transaction')
    require(all(row['event_id'] == event_id for row in rows if row['phase'].startswith('step:') or
                row['phase'].startswith('_storage_counts:')), 'trace event binding differs')
    guards = [row for row in rows if row['phase'] == '_storage_counts:exception']
    observed = []
    for row in guards:
        snapshot = row['snapshot']
        require(snapshot['in_transaction'] is True, 'capacity evidence was captured after rollback')
        observed.append(dict(phase=row['phase'], snapshot=snapshot, exception=row['extra']))
    return dict(storage_guard_exceptions=observed,
                measured_prefix_overflow=any(x['snapshot']['prefix_over_limit'] is True for x in observed),
                measured_frontier_overflow=any(x['snapshot']['frontier_over_limit'] is True for x in observed))
