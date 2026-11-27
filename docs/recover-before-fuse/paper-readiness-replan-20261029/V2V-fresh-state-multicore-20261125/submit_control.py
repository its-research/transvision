"""Submit the separately bound CPU4 unit0 qualification on an idle 130 agent."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'V2V-clearml-readbacks-20261124'))
from collect_verified_coverage import ClearML


def main():
    source = (ROOT / 'cpu4_full_unit0_control.py').read_text()
    compile(source, 'cpu4_full_unit0_control.py', 'exec')
    pin = hashlib.sha256(source.encode()).hexdigest()
    build = json.loads((ROOT / 'control-build.json').read_bytes())
    assert pin == build['worker_source_sha256']
    client = ClearML()
    parent_id = '663ee16c68c6493c8ba58ba3a5a986ac'
    queue = '5a84454c072349069e7b61af38637c6d'
    parent = client._api('tasks.get_by_id', {'task': parent_id})['task']
    name = 'V2V CPU4 full-unit0 frozen oracle qualification ' + pin[:14]
    existing = client._api('tasks.get_all', dict(project=[parent['project']],
        name='^' + re.escape(name) + '$', only_fields=['id', 'status']))['tasks']
    assert len(existing) <= 1
    if existing and existing[0]['status'] != 'created':
        print(json.dumps(dict(existing=existing, unchanged=True)))
        return
    workers = client._api('workers.get_all', {})['workers']
    listeners = [w for w in workers if any(q['id'] == queue for q in w.get('queues', []))]
    assert {w['id'] for w in listeners} == {
        '10.100.34.130-5090:gpu0,1,2,3', '10.100.34.130-5090:gpu4,5,6,7'}
    idle = next(w for w in listeners if w['id'].endswith(':gpu0,1,2,3'))
    assert not idle.get('task')
    assert not client._api('queues.get_by_id', {'queue': queue})['queue'].get('entries')
    if existing:
        task_id = existing[0]['id']
    else:
        task_id = client._api('tasks.clone', dict(task=parent_id,
            new_task_name=name, new_task_parent=parent_id))['id']
    print('CPU4_CONTROL_CREATED', task_id, flush=True)
    script = dict(parent['script'], entry_point='cpu4_full_unit0_control.py', diff=source)
    # Reuse the successful original image, binary, requirements and container
    # startup configuration. CPU process count is set inside the qualified entry.
    client._api('tasks.edit', dict(task=task_id, script=script,
        container=parent['container'], tags=['V2V', 'CPU4-qualification', 'frozen-oracle', 'not-coverage'],
        comment='User authorized CPU multicore adjustment. Complete unit0 qualification only; existing nine live verifications remain unchanged.'))
    current = client._api('tasks.get_by_id', {'task': task_id})['task']
    assert current['status'] == 'created' and current['script']['diff'] == source
    assert current['container'] == parent['container']
    record = dict(task=task_id, parent=parent_id, queue=queue, source_sha256=pin,
                  parallel_sources=build['sources'], expected=build['expected'],
                  goal_remains_paused=True, existing_tasks_modified=False,
                  at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'))
    (ROOT / 'control-task.json').write_text(json.dumps(record, indent=2) + '\n')
    assert client._api('tasks.enqueue', dict(task=task_id, queue=queue))['queued'] == 1
    print('CPU4_CONTROL_QUEUED', json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
