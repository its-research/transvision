"""Archive outputs of the selected V2V batches using read-only ClearML calls."""
import argparse
import json
import os
import time
from datetime import datetime
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError

from collect_native_m1 import download_verified, file_digest
from prepare_control_census import ClearML


JOBS = {
    '47921459f2b5434389d6ea9a47315672': {
        'geometry-validation-0-testoutput_CAV_data_2022-03-17-10-50-46_1',
        'geometry-validation-0-testoutput_CAV_data_2022-03-17-11-02-23_1',
        'geometry-validation-0-testoutput_CAV_data_2022-03-21-09-35-07_7',
        'geometry-validation-1-testoutput_CAV_data_2022-03-17-11-02-23_1',
        'geometry-validation-2-testoutput_CAV_data_2022-03-17-10-50-46_1',
        'geometry-validation-2-testoutput_CAV_data_2022-03-17-11-02-23_1',
        'geometry-validation-2-testoutput_CAV_data_2022-03-21-09-35-07_7',
    },
    '3b9333d89d25427fb979df9cc8707632': {f'geometry-{i}' for i in range(3)},
    '7dd323c0a38b4a4785ba471b743883d6': {f'geometry-{i}' for i in range(4)},
    'a2c63dcc77ea480786fea94d2cfe3a3b': {f'geometry-{i}' for i in range(4, 9)},
    '16e2d7696bc245b4acd61c4f409a57f4': {
        f'{prefix}-{i}' for i in range(4)
        for prefix in ('restricted-teacher', 'restricted-teacher-receipt')
    },
}
TERMINAL = {'completed', 'failed', 'stopped', 'closed', 'published'}


def collect(destination, verified):
    client = ClearML()
    observed = []
    for task_id, expected in JOBS.items():
        task = client._api('tasks.get_by_id', {'task': task_id})['task']
        if task['id'] != task_id:
            raise ValueError('unexpected ClearML task')
        folder = destination / task_id
        folder.mkdir(exist_ok=True)
        saved = {}
        for item in task.get('execution', {}).get('artifacts', []):
            key = item['key']
            if key not in expected:
                continue
            suffix = '.json' if '-receipt-' in key else '.tar.gz'
            target = folder / (key + suffix)
            signature = (item['hash'], item['content_size'])
            if not target.exists():
                with TemporaryDirectory(dir=folder) as scratch:
                    incoming = Path(scratch) / 'download'
                    download_verified(client, item, incoming)
                    incoming.replace(target)
            stat = target.stat()
            marker = (signature, stat.st_mtime_ns, stat.st_size)
            if verified.get(target) != marker:
                if stat.st_size != signature[1] or file_digest(target) != signature[0]:
                    raise ValueError(f'archive readback mismatch: {target}')
                verified[target] = marker
            saved[key] = {'path': str(target.relative_to(destination)),
                          'sha256': signature[0], 'bytes': signature[1]}
        observed.append({'task': task_id, 'status': task['status'], 'worker': task.get('last_worker'),
                         'artifacts': saved, 'missing': sorted(expected - saved.keys())})
    state = {'observed_at': datetime.now().astimezone().isoformat(), 'tasks': observed}
    pending = destination / f'.state-{os.getpid()}.tmp'
    pending.write_text(json.dumps(state, indent=2) + '\n')
    pending.replace(destination / 'state.json')
    return all(row['status'] in TERMINAL for row in observed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    verified = {}
    while True:
        try:
            finished = collect(args.destination, verified)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if not args.watch:
                raise
            print(datetime.now().isoformat(), type(exc).__name__, flush=True)
        else:
            if finished or not args.watch:
                break
        time.sleep(300)
