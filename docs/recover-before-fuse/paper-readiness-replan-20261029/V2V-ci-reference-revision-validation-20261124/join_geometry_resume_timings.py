"""Join measured worker timings for a seed-1337 resumed 310-event sequence."""
import math


def join_timings(group, prefix, isolated, committed_suffix, capacity_probe, final_tail):
    if type(group) is not int or group not in (0, 1, 2):
        raise ValueError('unknown geometry cohort')
    boundary = (272, 272, 273)[group]
    sections = (
        (0, boundary, prefix),
        (boundary, boundary + 1, isolated),
        (boundary + 1, 277, committed_suffix),
        (277, 278, capacity_probe),
        (278, 310, final_tail),
    )
    timings = []
    for start, stop, rows in sections:
        if len(rows) != stop - start:
            raise ValueError(f'incomplete timing interval [{start}, {stop})')
        for event, row in enumerate(rows, start):
            seconds = row['seconds']
            if (type(row['event']) is not int or row['event'] != event
                    or type(seconds) not in (int, float) or not math.isfinite(seconds)
                    or seconds <= 0):
                raise ValueError(f'invalid measured timing for event {event}')
            timings.append(dict(event=event, seconds=seconds))
    return timings


def read_segments(directory, group):
    import hashlib
    import json
    import tarfile

    labels = ('geometry-prefix', 'geometry-single-event-timing', 'geometry-capacity-detail',
              'member-spans-event277', 'member-spans-complete')
    files = {label: list(directory.glob(f'{label}-{group}-*.tar.readback.json')) for label in labels}
    missing = [label for label, paths in files.items() if not paths]
    if missing:
        raise FileNotFoundError(', '.join(missing))
    records = []
    for label, paths in files.items():
        path, = paths
        record = json.loads(path.read_bytes())
        if record.get('group', record.get('cohort')) != group:
            raise ValueError(f'{label} cohort differs')
        records.append(record)
    prefix, isolated, correction, probe, tail = records
    if not (tail['input_archive_sha256'] == probe['archive_sha256']
            and probe['input_archive_sha256'] == correction['input_archive_sha256']
            and prefix['sequence'] == probe['sequence'] == correction['sequence'] == tail['sequence']):
        raise ValueError('resumed segment provenance differs')

    def archive_member(label, pin, name):
        path = directory / f'{label}-{group}-{pin}.tar.gz'
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != pin:
                raise ValueError('segment archive hash differs')
        with tarfile.open(path) as archive:
            return json.load(archive.extractfile(name))

    first = archive_member(labels[0], prefix['archive_sha256'], 'output/timings.json')
    old = archive_member('geometry-suffix', correction['input_archive_sha256'], 'output/suffix-receipt.json')
    event = (272, 272, 273)[group]
    expected_event = f"nominal-10hz:{prefix['sequence']}:{event:06d}"
    if (isolated['event'] != expected_event
            or isolated['input_archive_sha256'] != prefix['original_archive_sha256']):
        raise ValueError('isolated timing does not continue the verified prefix')
    if old['input_archive_sha256'] != isolated['original_archive_sha256']:
        raise ValueError('isolated event archive differs from resumed input')
    timings = join_timings(group, first, [dict(event=event, seconds=isolated['seconds'])],
                           old['timings'], probe['timings'], tail['timings'])
    segments = [dict(calls=prefix['ci_calls'], fallbacks=prefix['ci_fallbacks']),
                isolated['ci'], correction['committed_ci'], probe['ci'], tail['ci']]
    for item in segments:
        if (any(type(item[key]) is not int for key in ('calls', 'fallbacks'))
                or not 0 <= item['fallbacks'] <= item['calls']):
            raise ValueError('invalid segment CI count')
    return timings, {key: sum(item[key] for item in segments) for key in ('calls', 'fallbacks')}


def export_committed_streams(database, events, predictions, audits):
    """Export SQLite commits in frozen schedule order into open binary streams."""
    import json
    import sqlite3
    from contextlib import closing

    uri = database.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        commits = connection.execute('SELECT event_id,prediction,audit FROM events ORDER BY ordinal')
        for event, (event_id, prediction, audit) in zip(events, commits, strict=True):
            pred = json.loads(prediction)
            attestation = json.loads(audit)
            if (event_id != event['event_id'] or attestation['event_id'] != event_id
                    or pred['sequence_id'] != event['sequence_id']
                    or attestation['sequence_id'] != event['sequence_id']
                    or pred['frame_id'] != event['frame_id']
                    or pred['box_reference_timestamp_us'] != event['reference_us']
                    or pred['decision_timestamp_us'] != event['decision_us']):
                raise ValueError(f'commit differs from frozen event {event_id}')
            predictions.write(prediction + b'\n')
            audits.write(audit + b'\n')
