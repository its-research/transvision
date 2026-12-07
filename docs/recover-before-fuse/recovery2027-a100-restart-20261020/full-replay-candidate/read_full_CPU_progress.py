"""Read production progress; log order does not establish scientific acceptance."""
import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_progress(events):
    progress = []
    for event in sorted(events, key=lambda e: e['timestamp'], reverse=True):
        # Lines within a single message are chronological even when messages
        # were requested in descending order. Preserve their original position.
        lines = list(enumerate(event.get('msg', '').splitlines()))
        for line_index, line in reversed(lines):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and 'stage' in row:
                progress.append(dict(row, timestamp=event['timestamp'],
                                     message_line_index=line_index))
    return progress


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    submission = json.loads((HERE / 'full-CPU-output-submission-20261021.json').read_text())
    task = Task.get_task(task_id=submission['task_id'])
    response = Session().send_request('events', 'get_task_log', json={
        'task': task.id, 'batch_size': 150, 'order': 'desc'})
    response.raise_for_status()
    progress = parse_progress(response.json()['data']['events'])
    result = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  task_id=task.id, status=str(task.status), last_worker=task.data.last_worker,
                  last_update=str(task.data.last_update), progress=progress,
                  artifacts={key: dict(bytes=a.size, sha256=a.hash, url=a.url)
                             for key, a in task.artifacts.items()})
    (HERE / 'full-CPU-output-live-20261021.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({**result, 'artifacts': list(result['artifacts'])}))


if __name__ == '__main__':
    main()
