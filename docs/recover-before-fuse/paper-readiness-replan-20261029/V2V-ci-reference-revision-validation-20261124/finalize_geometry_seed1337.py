"""Finish the three geometry cohorts after the independent final32 readbacks."""
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from assemble_geometry_seed1337 import run as assemble_ready
from assemble_native_sequence_replay import TRACKING_FILES
from build_resumed_geometry_resources import build
from collect_native_m1 import canonical, digest, file_digest
from dispatch_native_geometry import OUT
from inventory_geometry_shards import refresh
from stage_geometry_sequence_shard import stage_resumed


def finish():
    with tarfile.open(OUT / 'native-m1.tar.gz') as base:
        specs = json.load(base.extractfile('inputs.json'))
        schedules = []
        for group in range(3):
            joined = json.loads((OUT / f'geometry-resumed-{group}-timings-ci.json').read_bytes())
            target = OUT / f'geometry-resumed-{group}-resources.json'
            data = canonical(build(OUT, group, joined))
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f'group {group} resource receipt changed')
            else:
                with TemporaryDirectory(dir=OUT) as scratch:
                    tmp = Path(scratch) / 'resources.json'
                    tmp.write_bytes(data)
                    tmp.replace(target)
            raw = base.extractfile(specs[group]['schedule']).read()
            if digest(raw) != specs[group]['schedule_sha256']:
                raise ValueError('schedule digest differs')
            schedules.append(list(map(json.loads, raw.splitlines())))

    rows = refresh(OUT)
    if any(not row['ci'] or not row['production'] for row in rows):
        raise ValueError('missing production or CI receipt')
    for row in rows:
        if 'resource_sha256' in row['production']:
            events = [e for e in schedules[row['cohort']] if e['sequence_id'] == row['sequence']]
            stage_resumed(OUT, row, events)
    assemble_ready()
    for group, events in enumerate(schedules):
        folder = OUT / f'geometry-seed1337-assembled-{group}'
        receipt = json.loads((folder / 'receipt.json').read_bytes())
        by_seq = {r['sequence']: r for r in rows if r['cohort'] == group}
        if (receipt['fixture'] or receipt['status'] != 'software_replay_completed'
                or receipt['completed_events'] != len(events) or len(events) != 1993
                or len(by_seq) != 9 or receipt['completed_sequences'] != sorted(by_seq)
                or set(receipt['databases']) != set(by_seq) or set(receipt['files']) != set(TRACKING_FILES)):
            raise ValueError('assembled coverage differs')
        for name, pin in receipt['files'].items():
            if file_digest(folder / name) != pin:
                raise ValueError(f'assembled {name} changed')
        for seq, entry in receipt['databases'].items():
            shard = OUT / 'geometry-assembly-shards' / by_seq[seq]['production']['archive_sha256']
            original = json.loads((shard / 'receipt.json').read_bytes())
            if file_digest(folder / entry['path']) != entry['sha256'] or entry['sha256'] != original['databases'][seq]['sha256']:
                raise ValueError('assembled database differs from source shard')
        print(f'group {group}: verified 9 sequences, 1993 events', flush=True)


if __name__ == '__main__':
    finish()
