"""Independently download and inspect the bounded ClearML SQL profiles."""
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import time
from collect_revised_coverage import CoverageReader
from dispatch_native_geometry import OUT
from collect_native_m1 import download_verified, file_digest
from prepare_control_census import metadata_for
from dispatch_native_m1_readback import worker_inputs

TASK = 'f7033ee89fa54b9c92f4cbb319e8c8bb'


def collect():
    client = CoverageReader()
    task = client.get_task(TASK)
    keys = {a['key'] for a in task['execution'].get('artifacts', [])}
    records = worker_inputs(task, 'RECORDS')
    done = 0
    for group in range(3):
        key = f'sql-profile-{group}'
        if key not in keys:
            continue
        meta = metadata_for(task, key)
        with TemporaryDirectory(dir=OUT) as scratch:
            scratch = Path(scratch)
            archive = OUT / f'{key}-{meta["hash"]}.tar.gz'
            if not archive.exists():
                download_verified(client, meta, scratch/'archive')
                (scratch/'archive').replace(archive)
            if file_digest(archive) != meta['hash']:
                raise ValueError('SQL profile archive changed')
            with tarfile.open(archive) as tar:
                report = json.load(tar.extractfile('profile.json'))
            checkpoint = report['source_checkpoint']
            if (report['group'] != group or checkpoint['group'] != group
                    or checkpoint['committed'] != 278 or report['scope'] != 'bounded_sql_profile'):
                raise ValueError('SQL profile checkpoint scope differs')
            parent = client.get_task(records[group]['task'])
            parent_meta = metadata_for(parent, records[group]['key'])
            if parent_meta['hash'] != records[group]['sha256']:
                raise ValueError('SQL profile source binding changed')
            original = OUT / f"member-spans-event277-{group}-{records[group]['sha256']}.tar.gz"
            if file_digest(original) != records[group]['sha256']:
                raise ValueError('local independent source changed')
            with tarfile.open(original) as tar:
                if checkpoint != json.load(tar.extractfile('output/suffix-receipt.json')):
                    raise ValueError('SQL profile source receipt changed')
            report.update(task=TASK, archive_sha256=meta['hash'])
            data = json.dumps(report, indent=2)+'\n'
            dest = archive.with_suffix('.readback.json')
            if dest.exists() and dest.read_text() != data:
                raise ValueError('existing SQL profile readback differs')
            (scratch/'report').write_text(data)
            (scratch/'report').replace(dest)
        done += 1
    print(task['status'], 'SQL profiles independently read', done, '/3', flush=True)
    if done < 3 and task['status'] in ('failed','stopped','completed'):
        raise ValueError('terminal SQL diagnostic task has missing profiles')
    return done == 3


if __name__ == '__main__':
    while not collect():
        time.sleep(60)
