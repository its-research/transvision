"""Finish the November 29 mixed geometry batch after the seed-1337 archives are safe."""
import hashlib
import json
import sys
import time
from datetime import datetime
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError

from collect_deferred_native_artifacts import TERMINAL
from collect_native_m1 import file_digest
from prepare_control_census import ClearML

TASK = '7dd323c0a38b4a4785ba471b743883d6'
STARTED = '2026-11-29T09:37:09.328000+00:00'
PROGRAM = '994de342b493ce5d912be012bcf8e2aa425acde582a2403e1c408105a0ac9af4'
REQUIRED = {'geometry-0', 'geometry-1', 'geometry-2'}


def observe(client, archive):
    def task():
        row = client._api('tasks.get_by_id', {'task': TASK})['task']
        if row['id'] != TASK or row['started'] != STARTED or hashlib.sha256(
                row['script']['diff'].encode()).hexdigest() != PROGRAM:
            raise ValueError('geometry batch identity changed')
        return row

    row = task()
    artifacts = {a['key']: a for a in row['execution'].get('artifacts', [])}
    if row['status'] in TERMINAL or 'geometry-3' in artifacts:
        return 'finished', row['status']
    if row['status'] != 'in_progress' or row.get('status_message') == 'stopping':
        return 'waiting_for_agent', row['status']
    if not REQUIRED <= artifacts.keys():
        return 'waiting_for_uploads', sorted(REQUIRED - artifacts.keys())
    for key in sorted(REQUIRED):
        entry = artifacts[key]
        path = archive / TASK / (key + '.tar.gz')
        if not path.is_file():
            return 'waiting_for_local_archive', key
        if path.stat().st_size != entry['content_size'] or file_digest(path) != entry['hash']:
            raise ValueError(f'local readback mismatch for {key}')

    fresh = task()
    current = {a['key']: a for a in fresh['execution'].get('artifacts', [])}
    if fresh['status'] in TERMINAL or 'geometry-3' in current:
        return 'finished', fresh['status']
    if fresh['status'] != 'in_progress' or fresh.get('status_message') == 'stopping':
        return 'waiting_for_agent', fresh['status']
    if any(current.get(key) != artifacts[key] for key in REQUIRED):
        return 'waiting_for_stable_archives', sorted(REQUIRED)
    client._api('tasks.stop', {'task': TASK, 'force': False})
    return 'stop_requested', sorted(REQUIRED)


if __name__ == '__main__':
    archive = Path(sys.argv[1])
    previous = None
    while True:
        try:
            outcome = observe(ClearML(), archive)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            outcome = 'retry_read', type(exc).__name__
        if outcome != previous:
            print(datetime.now().astimezone().isoformat(), json.dumps(outcome), flush=True)
            previous = outcome
        if outcome[0] == 'finished':
            break
        time.sleep(60)
