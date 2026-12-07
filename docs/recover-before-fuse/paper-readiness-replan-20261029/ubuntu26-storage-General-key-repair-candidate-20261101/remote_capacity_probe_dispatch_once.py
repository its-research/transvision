"""Specific human grant required; no task creation or dispatch on import."""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json

HERE = Path(__file__).resolve().parent
API = 'http://10.100.35.118:8008'
FILES = 'http://10.100.34.118:8081'
QUEUE = 'fba9d89ec29e485a9f35df12dd7639ad'
WORKERS = {'ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7'}
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


def source():
    helper = (HERE / 'remote_storage_admission_readonly.py').read_text()
    assert helper.count("if __name__ == '__main__':") == 1
    helper = helper.split("if __name__ == '__main__':")[0]
    return helper + '''
from clearml import Task
task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                 task_name='remote-storage-byte-admission-once')
grant = json.loads(task.get_parameters()['General/authorization_json'])
assert grant['approved'] is True and grant['direct_human_reply_received'] is True
assert grant['scope'] == 'ubuntu26-2_readonly_storage_capacity_once'
assert grant['execution_count'] == 1 and grant['automatic_retry'] is False
assert task.get_output_destination().rstrip('/') == 'http://10.100.34.118:8081'
result = observe('/tmp', 22251650133, 42196000768, 8589934592)
result['task_id'] = task.id
result['authorized_scope'] = grant['scope']
result['original_storage_contract_unchanged'] = True
report = Path('readonly-byte-capacity.json')
report.write_text(json.dumps(result, indent=2) + '\\n')
assert task.upload_artifact('readonly-byte-capacity', artifact_object=report, wait_on_upload=True)
task.close()
'''


def validate_grant(grant, script_sha, dispatcher_sha):
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == 'ubuntu26-2_readonly_storage_capacity_once'
    assert grant['script_SHA256'] == script_sha
    assert grant['dispatcher_SHA256'] == dispatcher_sha
    assert grant['api_host'] == API and grant['files_host'] == FILES
    assert set(grant['eligible_workers']) == WORKERS
    assert grant['execution_count'] == grant['create_count'] == grant['enqueue_count'] == 1
    for name in ('source_publication_authorized', 'result_publication_authorized',
                 'readonly_nvidia_query_authorized', 'preserve_all_live_tasks',
                 'ubuntu26_route_exception_for_metadata_only'):
        assert grant[name] is True
    assert grant['automatic_retry'] is False


def admit_workers(workers, now):
    relevant = [w for w in workers if w['id'].startswith('ubuntu26-2:gpu')]
    assert relevant and all(not w.get('task') for w in relevant)
    consumers = [w for w in workers if any(q['id'] == QUEUE for q in w.get('queues', []))]
    assert {w['id'] for w in consumers} == WORKERS
    for w in consumers:
        stamp = w['last_activity_time']
        if not isinstance(stamp, dt.datetime):
            stamp = dt.datetime.fromisoformat(str(stamp).replace('Z', '+00:00'))
        assert 0 <= (now - stamp).total_seconds() < 90
        assert all(q.get('num_tasks', 0) == 0 for q in w['queues'] if q['id'] == QUEUE)


def validate_attempt_directory(path):
    assert Path(path).absolute() == HERE / 'remote-capacity-ubuntu26-General-key-repair-once'
    assert not Path(path).exists(), 'Preserve the first attempt; never repeat with a new directory'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--authorization', type=Path, required=True)
    ap.add_argument('--attempt-directory', type=Path, required=True)
    args = ap.parse_args()
    script = source()
    digest = hashlib.sha256(script.encode()).hexdigest()
    grant = json.loads(args.authorization.read_bytes())
    validate_grant(grant, digest, hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    validate_attempt_directory(args.attempt_directory)
    from clearml import Task
    from clearml.backend_api.session import Session
    assert Session.get_api_server_host() == API
    session = Session()
    def fresh():
        response = session.send_request('workers', 'get_all', json={})
        response.raise_for_status()
        body = response.json()
        assert body['meta']['result_code'] == 200
        admit_workers(body['data']['workers'], dt.datetime.now(dt.timezone.utc))
    fresh()
    args.attempt_directory.mkdir(exist_ok=False)
    state = {'script_SHA256': digest, 'automatic_retry': False, 'phase': 'create_requested'}
    def save():
        (args.attempt_directory / 'submission.json').write_text(json.dumps(state, indent=2)+'\n')
    save()
    task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                       task_name='remote-storage-byte-admission-once', task_type=Task.TaskTypes.testing,
                       binary='python')
    state['task_id'] = task.id
    save()
    task.output_uri = FILES
    task.set_script(repository='', branch='', commit='', working_dir='.', entry_point='probe.py', diff=script)
    task.set_packages(['clearml==2.1.2'])
    task.set_base_docker(IMAGE, docker_arguments='--security-opt=no-new-privileges')
    task.set_parameters({'General/authorization_json': json.dumps(grant, sort_keys=True)})
    task.reload()
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == digest
    fresh()
    state['phase'] = 'enqueue_requested'
    save()
    Task.enqueue(task, queue_id=QUEUE)
    state['phase'] = 'queued'
    save()
