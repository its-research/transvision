"""Assemble ready seed-1337 cohorts from their independent production shards."""
import json
import tarfile
from pathlib import Path

from assemble_native_sequence_replay import assemble, common_plan
from collect_native_m1 import file_digest, digest
from dispatch_native_geometry import OUT
from collect_revised_coverage import CoverageReader


def worker_root(client, task):
    logs = client._api('events.get_task_log', dict(task=task, order='desc', batch_size=1000))
    roots = set()
    for event in logs['events']:
        for line in event['msg'].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get('stage') == 'paper_replay_events':
                roots.add(Path(row['context']['output_directory']).parent)
    if len(roots) != 1:
        raise ValueError(f'expected one recorded execution root for task {task}')
    return roots.pop()


def run():
    records = json.loads((OUT/'geometry-seed1337-shard-inventory.json').read_bytes())
    sources = json.loads((OUT/'geometry-seed1337-admission-relocation-check.json').read_bytes())
    initial = '47921459f2b5434389d6ea9a47315672'
    package, = (path for path in OUT.glob('geometry-inputs-*.tar.gz')
                if file_digest(path) == sources[initial]['geometry_package_sha256'])
    with tarfile.open(package) as tar:
        name, = (n for n in tar.getnames() if Path(n).name == 'nominal-admission-1337.json')
        admission = tar.extractfile(name).read()
    if digest(admission) != sources[initial]['source_sha256']:
        raise ValueError('seed admission bytes changed')
    roots = {task: Path(data['root']) for task, data in sources.items()}
    with tarfile.open(OUT/'native-m1.tar.gz') as base:
        specs = json.load(base.extractfile('inputs.json'))
        for group in range(3):
            cohort = [r for r in records if r['cohort'] == group]
            shards, shard_roots = {}, {}
            for row in cohort:
                prod = row['production']
                if not prod:
                    continue
                folder = OUT/'geometry-assembly-shards'/prod['archive_sha256']
                if not folder.exists():
                    continue
                task = initial if 'resource_sha256' in prod else prod['task']
                if task not in roots:
                    roots[task] = worker_root(CoverageReader(), task)
                seq = row['sequence']
                shards[seq], shard_roots[seq] = folder, roots[task]
                common_plan(json.loads((folder/'plan.json').read_bytes()), seq, admission, shard_roots)
            print(group, 'verified source roots', len(shards), 'of 9', flush=True)
            if len(shards) != 9 or not all(row['ci'] for row in cohort):
                continue
            output = OUT/f'geometry-seed1337-assembled-{group}'
            if output.exists():
                continue
            raw = base.extractfile(specs[group]['schedule']).read()
            if digest(raw) != specs[group]['schedule_sha256']:
                raise ValueError('schedule changed')
            events = list(map(json.loads, raw.splitlines()))
            if len(events) != 1993:
                raise ValueError('incomplete cohort schedule')
            assemble(events, shards, output, admission_bytes=admission, shard_roots=shard_roots)


if __name__ == '__main__':
    run()
