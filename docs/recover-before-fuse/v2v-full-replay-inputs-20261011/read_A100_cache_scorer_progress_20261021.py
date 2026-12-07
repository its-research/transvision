"""Read only structured production progress; never echo agent configuration."""
import datetime
import argparse
import json
from pathlib import Path

from clearml import Task
from clearml.backend_api.session import Session

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', type=Path, default=HERE / 'A100-cache-scorer-submission-20261021.json')
    args = parser.parse_args()
    submission = json.loads(args.submission.read_text())
    task = Task.get_task(task_id=submission['task_id'])
    response = Session().send_request('events', 'get_task_log', json={
        'task': task.id, 'batch_size': 1000, 'order': 'desc'})
    response.raise_for_status()
    progress = []
    for event in response.json()['data']['events']:
        for line in event.get('msg', '').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if row.get('stage') in ('native_cache_CUDA_scorer_qualification', 'actual_runtime_dependencies_verified'):
                progress.append(dict(row, timestamp=event.get('timestamp')))
            elif row.get('actual_CUDA_cache_scorer_prefix_numeric_pass') is True:
                progress.append(dict(row, timestamp=event.get('timestamp')))
    report = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  task_id=task.id, status=str(task.status), last_worker=task.data.last_worker,
                  last_update=str(task.data.last_update), actual_production_progress=progress,
                  artifacts={key: dict(bytes=value.size, sha256=value.hash, url=value.url)
                             for key, value in task.artifacts.items()},
                  whole_package_ETA=None, scientific_acceptance=False)
    destination = HERE / ('A100-cache-scorer-live-progress-' + task.id + '.json')
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
