"""Submit one new cache/CUDA scorer qualification; never retry a failed job."""
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = '10.100.34.18-A100:gpu4,5,6,7'
QUEUE = '9350f33af13a448da8339eb7bea52fdf'
NAME = 'V2V seed2027 four-A100 frozen cache CUDA scorer prefix108 uuid-fixed 20261021'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    state_path = HERE / 'A100-cache-scorer-uuid-fixed-submission-20261021.json'
    assert not state_path.exists(), 'Inspect the existing attempt; no automatic retry'
    approval = json.loads((HERE / 'A100-cache-scorer-UUID-retry-authority-20261021.json').read_text())
    assert approval['approved_once'] is True and approval['previous_failed_task'] == 'df06f22b33a641a288b49104b4df266a'
    package = json.loads((HERE / 'A100-scorer-payload-v4-20261021.json').read_text())
    control = json.loads((HERE / 'A100-scorer-UUID-runtime-restore-control-20261021.json').read_text())
    plan_path = Path(package['plan'])
    assert sha(plan_path) == package['plan_sha256'] == control['plan_sha256']
    assert approval['qualification_plan_sha256'] == package['plan_sha256']
    dependencies = json.loads((HERE / 'A100-cache-scorer-dependency-import-control-20261021.json').read_text())
    assert dependencies['source_import_control_passed']
    old_package=json.loads((HERE/'A100-scorer-payload-v3-20261021.json').read_text())
    assert dependencies['sealed_plan_sha256']==old_package['plan_sha256']
    old_plan=json.loads(Path(old_package['plan']).read_text())
    new_plan=json.loads(plan_path.read_text())
    assert {k for k in old_plan if old_plan[k]!=new_plan[k]}=={'payload_members','source_metadata_archive'}
    assert [k for k in old_plan['payload_members'] if old_plan['payload_members'][k]!=new_plan['payload_members'][k]]==['score_cache_core.py']
    uuid_controls=json.loads((HERE/'A100-scorer-UUID-fix-controls-20261021.json').read_text())
    assert uuid_controls['scoring_body_byte_identical'] and uuid_controls['sha256']==sha(HERE/'score_cache_CUDA_core_uuid_fixed_20261021.py')
    plan = json.loads(plan_path.read_text())
    bootstrap_path = HERE / 'bootstrap_A100_cache_scorer_runtime_deps_20261021.py'
    source = bootstrap_path.read_text()
    assert sha(bootstrap_path) == control['bootstrap_sha256']
    assert control['all_restored_file_bytes_verified'] is True
    assert control['actual_cache_members_restored'] == len(plan['cache_members']) == 7973
    assert control['actual_payload_members_checked'] == len(plan['payload_members']) == 102
    assert sha(HERE / 'score_cache_CUDA_core_uuid_fixed_20261021.py') == plan['payload_members']['score_cache_core.py']['sha256']
    assert sha(HERE / 'verify_cache_CUDA_scores_20261021.py') == plan['payload_members']['verify_cache_scores.py']['sha256']
    assert plan['branch_state_execution_authorized'] is False
    assert plan['world_size'] == 4 and plan['events_per_sequence_per_delay'] == 4
    wheels = json.loads((HERE / 'A100-scorer-runtime-wheel-package-20261021.json').read_text())
    import_pins = json.loads((HERE / 'A100-scorer-runtime-wheel-import-pins-20261021.json').read_text())
    assert import_pins['wheel_archive_sha256'] == wheels['archive']['sha256']
    assert approval['bootstrap_sha256'] == sha(bootstrap_path)
    assert approval['runtime_dependencies_sha256'] == wheels['archive']['sha256']
    files = {'qualification-plan': plan_path,
             'cache-archive': Path(package['cache_archive']['path']),
             'source-metadata': Path(package['source_metadata_archive']['path']),
             'runtime-dependencies': Path(wheels['archive']['path'])}
    specs = {key: dict(bytes=path.stat().st_size, sha256=sha(path)) for key, path in files.items()}
    for key, field in [('cache-archive', 'cache_archive'), ('source-metadata', 'source_metadata_archive')]:
        assert specs[key] == {k: plan[field][k] for k in ('bytes', 'sha256')}
    assert specs['cache-archive']['sha256'] == control['cache_archive_sha256']
    assert specs['source-metadata']['sha256'] == control['payload_archive_sha256']
    assert specs['runtime-dependencies'] == {k:wheels['archive'][k] for k in ('bytes','sha256')}
    recipe = dict(bootstrap_sha256=sha(bootstrap_path), qualification_plan=specs['qualification-plan'],
                  runtime_dependencies=specs['runtime-dependencies'], dependency_members=wheels['members'],
                  dependency_pins=wheels['dependency_pins'], dependency_import_sha256=import_pins['dependency_import_sha256'])
    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()

    def resources():
        response = session.send_request('workers', 'get_all', json={})
        response.raise_for_status()
        now = datetime.datetime.now(datetime.timezone.utc)
        observed = []
        for row in response.json()['data']['workers']:
            if not row['id'].startswith('10.100.34.18-A100:gpu'):
                continue
            cards = set(map(int, row['id'].split(':gpu')[1].split(',')))
            if not cards & {4, 5, 6, 7}:
                continue
            assert not row.get('task'), 'Physical GPU intersection occupied'
            age = (now - datetime.datetime.fromisoformat(row['last_activity_time'])).total_seconds()
            assert 0 <= age < 90
            observed.append(dict(worker=row['id'], age_seconds=age))
        assert any(row['worker'] == WORKER for row in observed)
        return dict(checked_at=now.isoformat(), overlapping_workers=observed)

    previous = Task.get_task(task_id=approval['previous_failed_task'])
    assert str(previous.status) == 'failed'
    capacity = resources()
    assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Inference', task_name='^' + NAME + '$')
    parent = Task.get_task(task_id='03225babc6c34e45b56f202190ddfcb0')
    assert str(parent.status) == 'completed'
    container = parent.data.to_dict()['container']
    assert container['image'] == 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
    state = dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 task_id=None, status='clone_requested', expected_worker=WORKER, queue_id=QUEUE,
                 recipe=recipe, input_assets=specs, capacity=capacity,
                 previous_failed_task_preserved=previous.id, retry_authority=approval,
                 pip_requirements=dependencies['candidate_pip_requirements'],
                 automatic_retry_allowed=False, branch_state_executed=False,
                 scientific_acceptance=False, scope='new frozen cache/scorer prefix qualification, 108 events; no tracker')

    def save():
        state_path.write_text(json.dumps(state, indent=2) + '\n')

    with state_path.open('x') as stream:
        json.dump(state, stream, indent=2)
    task = Task.clone(parent, name=NAME)
    state.update(task_id=task.id, status='created'); save()
    script = parent.data.script.to_dict()
    script.update(repository='', entry_point=bootstrap_path.name, working_dir='.', diff=source)
    script['requirements'] = {'pip': dependencies['candidate_pip_requirements']}
    response = session.send_request('tasks', 'edit', json={'task': task.id, 'script': script})
    response.raise_for_status()
    assert response.json()['meta']['result_code'] == 200
    task.set_parameters({'General/recipe': json.dumps(recipe, sort_keys=True, separators=(',', ':'))})
    task.set_tags(['A1004-cache-scorer-qualification', 'no-tracker', 'prefix108', 'independent1e-4pending'])
    for key, path in files.items():
        assert task.upload_artifact(key, artifact_object=path, wait_on_upload=True)
        task.reload()
        artifact = task.artifacts[key]
        assert artifact.hash == specs[key]['sha256'] and artifact.size == specs[key]['bytes']
        state.setdefault('uploaded_assets', []).append(key); save()
    task.reload()
    assert task.data.script.diff == source
    assert task.data.script.requirements['pip'] == dependencies['candidate_pip_requirements']
    assert json.loads(task.get_parameters()['General/recipe']) == recipe
    assert task.data.to_dict()['container'] == container
    state.update(capacity=resources(), status='enqueue_requested'); save()
    Task.enqueue(task, queue_id=QUEUE)
    task.reload()
    state.update(status=str(task.status), enqueued_at=datetime.datetime.now(datetime.timezone.utc).isoformat()); save()
    print(json.dumps(dict(task_id=task.id, status=str(task.status), expected_worker=WORKER,
                          branch_state_executed=False, scientific_acceptance=False)))


if __name__ == '__main__':
    main()
