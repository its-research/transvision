"""Read live ClearML metadata and compact progress; never mutate a Task."""
from pathlib import Path
import datetime
import json
import shutil
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
TASKS = {'0001-storage': '4c1df34213a244ccbe0d16c5325d6dcc',
         '0008-numeric': '5c26a913590b41f88e5088804de59f3e'}


def main():
    assert sys.platform == 'linux'
    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()
    result = {'at': datetime.datetime.now().astimezone().isoformat(), 'tasks': []}
    for role, task_id in TASKS.items():
        task = Task.get_task(task_id=task_id)
        data = task.data.to_dict()
        events = session.send_request('events', 'get_task_log', json={
            'task': task_id, 'batch_size': 40, 'order': 'desc'}).json()['data'].get('events', [])
        progress = []
        for event in events:
            for line in reversed(event.get('msg', '').splitlines()):
                if any(word in line.lower() for word in ('secret', 'password', 'token', 'access_key', 'credential')):
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    if any(word in line for word in ('AssertionError', 'Traceback', 'RuntimeError', 'Segmentation fault')):
                        progress.append({'timestamp': event.get('timestamp'), 'error': line[:1000]})
                    continue
                if isinstance(value, dict) and any(key in value for key in (
                        'source_progress', 'source7_progress', 'status', 'stage', 'event', 'phase')):
                    progress.append({'timestamp': event.get('timestamp'), 'value': value})
            if len(progress) >= 3:
                break
        result['tasks'].append({'role': role, 'id': task_id, 'status': str(task.status),
            'worker': data.get('last_worker'), 'last_update': str(data.get('last_update')),
            'artifacts': {k: {'bytes': v.size, 'sha256': v.hash} for k, v in task.artifacts.items()},
            'recent_progress': progress[:3]})
    source = ROOT / 'source7-0010-once'
    start = json.loads((source / 'start.json').read_bytes())
    proc = Path('/proc') / str(start.get('receiver_pid', start.get('pid'))) / 'io'
    result['source0010'] = {'complete_files': len(list(source.glob('file-*-complete.json'))),
        'complete_source_exists': (source / 'complete-source-seven.json').exists(),
        'receiver_io': proc.read_text() if proc.exists() else None}
    result['112_free_bytes'] = shutil.disk_usage(ROOT).free
    result['qualified_sequences'] = 24
    result['running_tasks_not_qualified'] = True
    path = ROOT / ('active-next-sequences-' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S') + '.json')
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
