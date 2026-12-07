"""Submit full 46-sequence/7445-event replay only after independent gates pass.

Manual invocation only. No retry, stop, reset, source commit, or push.
"""
import datetime
import hashlib
import json
from pathlib import Path
from check_output_gates import check

ROOT = Path(__file__).resolve().parent
WORKER = '10.100.34.18-A100:gpu4,5,6,7'
QUEUE = '9350f33af13a448da8339eb7bea52fdf'
NAME = 'RBF seed2027 full46 recovery-off bound four-A100 verified112 threads8 20261020'


def main():
    record = ROOT / 'full-submission.json'
    assert not record.exists(), 'existing submission must be inspected; never resubmit automatically'
    gates = check()  # Must run before any ClearML mutation.
    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()

    def resources():
        response = session.send_request('workers', 'get_all', json={})
        response.raise_for_status()
        workers = response.json()['data']['workers']
        now = datetime.datetime.now(datetime.timezone.utc)
        found = False
        observed = []
        for worker in workers:
            if not worker['id'].startswith('10.100.34.18-A100:gpu'):
                continue
            cards = set(map(int, worker['id'].split(':gpu')[1].split(',')))
            if cards & {4, 5, 6, 7}:
                assert not worker.get('task'), 'physical GPU overlap with live task'
                age = (now - datetime.datetime.fromisoformat(worker['last_activity_time'])).total_seconds()
                assert 0 <= age < 90, 'stale worker'
                observed.append({'worker': worker['id'], 'age_seconds': age})
            found |= worker['id'] == WORKER
        assert found
        return {'checked_at': now.isoformat(), 'overlapping_workers': observed,
                'runtime_physical_UUID_and_process_recheck_required': True}

    capacity = resources()
    assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Inference', task_name='^' + NAME + '$')
    parent = Task.get_task(task_id='cd4853a74c57448a98ccf72c0a7c4b07')
    assert str(parent.status) == 'completed'
    plan = json.loads((ROOT / 'plan.json').read_text())
    source = (ROOT / 'bootstrap.py').read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == plan['bootstrap_sha256']
    qualified = json.loads((ROOT.parent / 'four-gpu-integration-20261020/plan.json').read_text())
    for field in ('configuration', 'checkpoint', 'source', 'source_replacements', 'exclusive_patches', 'events', 'forward_outputs', 'world_size', 'scoring_atol', 'scoring_rtol'):
        assert plan[field] == qualified[field], field
    assert plan['threaded_optimization']['source_sha256'] == qualified['threaded_optimization']['source_sha256']
    assert plan['threaded_optimization']['threads_per_rank'] == [8, 8, 8, 8]
    plan['threaded_optimization']['expected_GPU_UUIDs'] = qualified['threaded_optimization']['expected_GPU_UUIDs']
    assert 'integration_scope' not in plan
    canonical = json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False)
    task = Task.clone(parent, name=NAME)
    state = {'task_id': task.id, 'status': 'created', 'expected_worker': WORKER,
             'output_gates': gates, 'capacity': capacity, 'plan': plan,
             'full_scientific_acceptance': False}

    def save():
        record.write_text(json.dumps(state, indent=2) + '\n')

    save()
    script = parent.data.to_dict()['script']
    script.update(repository='', entry_point='bootstrap.py', working_dir='.', diff=source)
    response = session.send_request('tasks', 'edit', json={'task': task.id, 'script': script})
    response.raise_for_status()
    assert response.json()['meta']['result_code'] == 200
    task.set_parameters({'General/plan': canonical, 'General/recipe_sha256': hashlib.sha256(canonical.encode()).hexdigest()})
    task.set_tags(['4xA100', 'full46-recovery-off', 'threads8', 'independent-full-acceptance-pending'])
    task.reload()
    assert task.data.to_dict()['script']['diff'] == source
    state['capacity'] = resources()
    state['status'] = 'enqueue_requested'
    save()
    Task.enqueue(task, queue_id=QUEUE)
    task.reload()
    state['status'] = str(task.status)
    save()
    print(json.dumps({'task_id': task.id, 'status': state['status']}))


if __name__ == '__main__':
    main()
