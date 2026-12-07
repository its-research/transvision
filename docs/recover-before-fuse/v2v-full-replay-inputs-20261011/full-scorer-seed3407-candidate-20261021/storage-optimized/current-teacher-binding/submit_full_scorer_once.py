"""One source-bound full seed1337 scorer dispatch on the user-authorized ubuntu26-2 environment."""
import ast
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

HERE = Path(__file__).resolve().parent
RECORD = HERE / 'full-scorer-submission.json'
QUEUE = '9350f33af13a448da8339eb7bea52fdf'
WORKER = '10.100.34.18-A100:gpu4,5,6,7'
NAME = 'A100 seed3407 full5979 CUDA scorer storage optimized 20261021'


def main():
    prepared = json.loads((HERE / 'prepared-submission.json').read_text())
    source = Path(prepared['bootstrap_path']).read_text()
    ast.parse(source)
    assert hashlib.sha256(source.encode()).hexdigest() == prepared['recipe']['bootstrap_sha256']
    assert prepared['seed']==3407 and prepared['numeric_tolerance']=={'atol':1e-4,'rtol':1e-4}
    for key, path in prepared['upload_files'].items():
        data = Path(path).read_bytes()
        assert len(data) == prepared['input_assets'][key]['bytes']
        assert hashlib.sha256(data).hexdigest() == prepared['input_assets'][key]['sha256']
    gate=json.loads((HERE/'full-scorer-launch-admission.json').read_text())
    assert gate['admitted'] is True and gate['seed']==3407
    assert gate['plan_sha256']==prepared['recipe']['qualification_plan']['sha256']
    assert gate['predecessor_terminal_byte_acceptance'] is True
    other=Path('/Users/lbin/transvision/docs/recover-before-fuse/ubuntu26-2-admission-20261021/scorer3407-route-candidate/full-scorer-submission.json')
    assert not other.exists(), 'Other route attempt exists; preserve and reconcile, never duplicate'
    session = Session()
    assert str(Task.get_task(task_id='7d4d3d5a5b3d4c24a8d45a10345a5a5d').status) == 'completed'
    parent = Task.get_task(task_id='644720b18626441f8949838e9c9729a9')
    assert str(parent.status) == 'completed'
    assert parent.data.to_dict()['container']['image'].endswith('@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb')

    def free_workers():
        response = session.send_request('workers', 'get_all', json={})
        response.raise_for_status()
        now = datetime.datetime.now(datetime.timezone.utc)
        selected = []
        for worker in response.json()['data']['workers']:
            if worker['id'] not in {WORKER, '10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'}:
                continue
            assert not worker.get('task'), 'overlapping worker is occupied'
            assert 0 <= (now-datetime.datetime.fromisoformat(worker['last_activity_time'])).total_seconds() < 90
            selected.append(worker['id'])
        assert set(selected) == {WORKER, '10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'}
        response = session.send_request('queues', 'get_all', json={'id': [QUEUE]})
        response.raise_for_status()
        queues = response.json()['data']['queues']
        assert len(queues) == 1 and all(not q.get('entries') for q in queues)
        return dict(checked_at=now.isoformat(), all_overlapping_workers_idle=selected,
                    four_physical_GPUs_reserved_teacher_other_four_preserved=True)

    with (HERE / 'full-scorer-dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not RECORD.exists(), 'preserve and inspect the recorded attempt; never duplicate'
        assert not Task.get_tasks(project_name=parent.get_project_name(), task_name='^'+re.escape(NAME)+'$')
        state = dict(status='create_requested', task_id=None, recipe=prepared['recipe'],
                     resources=free_workers(), teacher_modified=False, production_modified=False,
                     full_scorer_started=False, automatic_retry=False,
                     authority='User: 使用A100四卡; 按计划推进; continuous qualified downstream work. New seed3407 scorer; no failed experiment retry.')

        def save():
            RECORD.write_text(json.dumps(state, indent=2)+'\n')

        save()
        task = Task.clone(source_task=parent, name=NAME)
        state.update(task_id=task.id, status='created')
        save()
        script = parent.data.script.to_dict()
        script.update(repository='', entry_point='bootstrap_complete_scorer.py', working_dir='.', diff=source)
        response = session.send_request('tasks', 'edit', json={'task': task.id, 'script': script})
        response.raise_for_status()
        assert response.json()['meta']['result_code'] == 200
        task.set_parameters({'General/recipe': json.dumps(prepared['recipe'], sort_keys=True),
                             'General/complete_scorer': True, 'General/expected_worker': WORKER})
        task.set_tags(['A100-full3407', 'complete5979-scorer', 'GPU4-7-teacher-preserved', 'no-teacher-mutation'])
        state['input_readbacks'] = {}
        with requests.Session() as http:
            http.headers.update(session.add_auth_headers({}))
            for key, path in prepared['upload_files'].items():
                task.upload_artifact(key, artifact_object=Path(path), wait_on_upload=True)
                task.reload()
                item = task.artifacts[key]
                expected = prepared['input_assets'][key]
                assert item.size == expected['bytes'] and item.hash == expected['sha256']
                address = urlsplit(item.url)
                assert address.scheme == 'http' and address.netloc in {'10.100.34.118:8081', '10.100.35.118:8081'}
                count = 0
                digest = hashlib.sha256()
                with http.get(address._replace(netloc="10.100.34.118:8081").geturl(), headers={'Accept-Encoding': 'identity'}, stream=True,
                              timeout=(15, 120), allow_redirects=False) as response:
                    response.raise_for_status()
                    assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') == 'identity'
                    for block in response.iter_content(1024**2):
                        count += len(block)
                        assert count <= item.size
                        digest.update(block)
                assert count == item.size and digest.hexdigest() == item.hash
                state['input_readbacks'][key] = dict(bytes=count, sha256=digest.hexdigest())
                save()
        task.reload()
        assert task.data.script.diff == source and task.data.to_dict()['container'] == parent.data.to_dict()['container']
        state.update(resources=free_workers(), status='enqueue_requested')
        save()
        Task.enqueue(task, queue_id=QUEUE)
        task.reload()
        state['status'] = str(task.status)
        state['full_scorer_submitted'] = True
        save()
        print(json.dumps(state))


if __name__ == '__main__':
    main()
