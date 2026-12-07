"""Inventory independently read-back full geometry shards by frozen schedule key."""
import json
import tarfile
from collections import Counter
from dispatch_native_geometry import OUT
from collect_native_m1 import canonical, file_digest, digest


def inventory(root):
    schedule = json.loads((root/'geometry-seed1337-schedule-coverage.json').read_bytes())
    rows = {(r['cohort'], r['sequence']): dict(cohort=r['cohort'], sequence=r['sequence'],
            events=r['events'], production=None, ci=None) for r in schedule}
    if len(schedule) != len(rows) or len(rows) != 27:
        raise ValueError('expected 27 unique sequence and delay pairs')
    with tarfile.open(root/'native-m1.tar.gz') as archive:
        specs = json.load(archive.extractfile('inputs.json'))
        for group in range(3):
            spec = specs[group]
            raw = archive.extractfile(spec['schedule']).read()
            if digest(raw) != spec['schedule_sha256']:
                raise ValueError('frozen schedule digest differs')
            counts = Counter(json.loads(line)['sequence_id'] for line in raw.splitlines())
            indexed = {seq: row['events'] for (g, seq), row in rows.items() if g == group}
            if counts != indexed or len(counts) != 9 or sum(counts.values()) != 1993:
                raise ValueError(f'cohort {group} inventory differs from frozen schedule')
    for path in sorted(root.glob('geometry-validation-*.tar.readback.json')):
        r = json.loads(path.read_bytes())
        if r['error'] is not None or r['committed'] != r['total'] or 'matched_original_streams' in r:
            continue
        row = rows[r['cohort'], r['sequence']]
        if row['production'] is not None or r['total'] != row['events']:
            raise ValueError('ambiguous production shard or wrong event count')
        row['production'] = dict(task=r['task'], archive_sha256=r['archive_sha256'],
                                 readback_sha256=file_digest(path))
        if 'ci_calls' in r:
            row['ci'] = dict(task=r['task'], calls=r['ci_calls'], fallbacks=r['ci_fallbacks'])
    for path in sorted(root.glob('geometry-production-ci-*.json')):
        bound = json.loads(path.read_bytes())
        row = rows[bound['cohort'], bound['sequence']]
        if (row['ci'] is not None or row['production'] is None
                or row['production']['archive_sha256'] != bound['production_archive_sha256']
                or row['events'] != bound['events']):
            raise ValueError('CI count binding differs from production')
        row['ci'] = dict(task=bound['ci_task'], calls=bound['calls'], fallbacks=bound['fallbacks'],
                         binding_sha256=file_digest(path))
    for group in range(3):
        joined_path = root/f'geometry-resumed-{group}-timings-ci.json'
        resource_path = root/f'geometry-resumed-{group}-resources.json'
        if not joined_path.exists() or not resource_path.exists():
            continue
        joined = json.loads(joined_path.read_bytes())
        resource = json.loads(resource_path.read_bytes())
        name, = (name for name in joined['sources'] if name.startswith(f'member-spans-complete-{group}-'))
        tail_path = root/name
        if tail_path.parent != root or file_digest(tail_path) != joined['sources'][name]:
            raise ValueError('final checkpoint readback changed')
        tail = json.loads(tail_path.read_bytes())
        row = rows[group, tail['sequence']]
        if (row['production'] is not None or tail['error'] is not None or tail['group'] != group
                or tail['scope'] != 'final_32_events' or joined['group'] != group
                or tail['committed'] != row['events'] or row['events'] != 310
                or resource['latency']['events'] != 310 or set(resource['databases']) != {tail['sequence']}
                or [r['event'] for r in joined['timings']] != list(range(310))):
            raise ValueError('inconsistent complete resumed shard')
        row['production'] = dict(task=tail['task'], archive_sha256=tail['archive_sha256'],
                                 readback_sha256=joined['sources'][name], streams=tail['full_streams'],
                                 resource_sha256=file_digest(resource_path))
        row['ci'] = dict(**joined['ci'], binding_sha256=file_digest(joined_path))
    return list(rows.values())


def refresh(root):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    rows = inventory(root)
    target = root/'geometry-seed1337-shard-inventory.json'
    data = canonical(rows)
    if not target.exists() or target.read_bytes() != data:
        with TemporaryDirectory(dir=root) as tmp:
            pending = Path(tmp)/'index'
            pending.write_bytes(data)
            pending.replace(target)
    return rows


if __name__ == '__main__':
    import argparse
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        try:
            rows = refresh(OUT)
        except json.JSONDecodeError as error:
            if not args.watch:
                raise
            print(f'Incomplete or invalid receipt: {error}', flush=True)
        else:
            totals = len(rows), sum(bool(r['production']) for r in rows), sum(bool(r['ci']) for r in rows)
            print(*totals, flush=True)
            if not args.watch or totals == (27, 27, 27):
                break
        time.sleep(60)
