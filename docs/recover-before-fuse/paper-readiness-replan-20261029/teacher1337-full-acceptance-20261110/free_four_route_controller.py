"""Single ClearML synthetic admission on a physically idle four-card worker."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', choices=['5090', '2080ti'])
    parser.add_argument('mode', choices=['preflight', 'launch', 'observe', 'collect'])
    args = parser.parse_args()
    key = args.profile
    plan = json.loads((ROOT / ('four-gpu-route-plan-' + key + '.json')).read_bytes())
    raw = (ROOT / plan['entry']).read_bytes()
    assert len(raw) == plan['entry_bytes'] and sha(ROOT / plan['entry']) == plan['entry_SHA256']
    assert plan['synthetic_only'] is True and plan['numerical_execution'] is False
    assert plan['extra_privileges'] is False and plan['existing_tasks_modified'] is False
    assert plan['routing_only_reverse_equal'] is True and len(plan['gate_controls']) == 7
    gate_path = ROOT / plan['physical_gate']
    assert sha(gate_path) == plan['physical_gate_SHA256']
    spec = importlib.util.spec_from_file_location('physical_four_card_gate', gate_path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    os.environ['CLEARML_API_HOST'] = plan['API']
    os.environ['CLEARML_FILES_HOST'] = plan['destination']
    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()
    def fresh():
        workers = gate.api(session, 'workers', 'get_all', {})['workers']
        queues = gate.api(session, 'queues', 'get_all', {})['queues']
        candidates = gate.gate(workers, queues, datetime.datetime.now(datetime.timezone.utc))
        return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), candidates=candidates,
                    workers=[{k:w.get(k) for k in ('id', 'last_activity_time', 'task', 'queues')}
                             for w in workers if w['id'].startswith(plan['profile']['host'] + ':gpu')],
                    queues=[q for q in queues if q['id'] in (plan['queue'], plan['queue8'])])
    attempt = ROOT / ('four-gpu-route-attempt-' + key + '.json')
    if args.mode in ('preflight', 'launch'):
        try:
            admission = fresh()
        except AssertionError as exc:
            print(json.dumps(dict(status='hold_physical_gate', reason=str(exc), Task_created=False)))
            return
        if args.mode == 'preflight':
            print(json.dumps(dict(status='physical_gate_passed', admission=admission, Task_created=False)))
            return
        state = dict(at=datetime.datetime.now().astimezone().isoformat(), admission=admission,
                     stage='create_requested', task_id=None, entry_SHA256=plan['entry_SHA256'],
                     plan_SHA256=sha(ROOT / ('four-gpu-route-plan-' + key + '.json')),
                     numerical_execution=False, automatic_retry=False)
        save(attempt, state)
        def record():
            attempt.write_text(json.dumps(state, indent=2) + '\n')
        try:
            task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                task_name=plan['profile']['task_name'], task_type=Task.TaskTypes.testing, detect_repository=False)
            state['task_id'] = task.id
            record()
            script = dict(repository='', entry_point=plan['entry'], working_dir='.', diff=raw.decode(),
                          requirements={'pip':'clearml==2.1.5'}, binary='python')
            container = dict(image=plan['image'], setup_shell_script='', arguments=
                '-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility')
            gate.api(session, 'tasks', 'edit', dict(task=task.id, script=script, container=container))
            task.output_uri = plan['destination']
            task.reload()
            assert task.data.script.diff == raw.decode() and task.data.to_dict()['container'] == container
            state['enqueue_admission'] = fresh()
            state['stage'] = 'enqueue_requested'
            record()
            Task.enqueue(task, queue_id=plan['queue'])
            state['stage'] = 'submitted'
            record()
            print(json.dumps(state))
        except BaseException as exc:
            state.update(stage='failed_preserve_no_retry', error_type=type(exc).__name__, error=str(exc))
            record()
            raise
        return
    state = json.loads(attempt.read_bytes())
    assert state['stage'] == 'submitted' and state['task_id']
    task = Task.get_task(task_id=state['task_id'])
    task.reload()
    status = str(task.status)
    observed = dict(task_id=task.id, status=status, worker=task.data.to_dict().get('last_worker'),
                    artifacts=list(task.artifacts))
    if args.mode == 'observe':
        print(json.dumps(observed))
        return
    assert status in ('completed', 'failed', 'stopped'), 'Wait for the existing task; never resubmit'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == plan['entry_SHA256']
    assert task.data.to_dict()['container']['image'] == plan['image']
    output = ROOT / ('four-gpu-route-readback-' + key + '-once')
    output.mkdir(exist_ok=False)
    import requests
    from urllib.parse import urlsplit
    pins = {}
    for name, artifact in sorted(task.artifacts.items()):
        assert Path(name).name == name and name not in ('.', '..')
        assert 0 <= artifact.size < 1024**2
        url = urlsplit(artifact.url)
        assert url.scheme == 'http' and url.netloc == '10.100.34.118:8081'
        with requests.get(artifact.url, stream=True, allow_redirects=False, timeout=(15,90),
                          headers=session.add_auth_headers({'Accept-Encoding':'identity'})) as response:
            assert response.status_code == 200 and response.headers.get('Content-Encoding','identity') == 'identity'
            response.raw.decode_content = False
            data = response.raw.read(artifact.size + 1)
            assert len(data) == artifact.size and response.raw.read(1) == b''
        assert hashlib.sha256(data).hexdigest() == artifact.hash
        with (output / name).open('xb') as stream:
            stream.write(data)
        assert sha(output / name) == artifact.hash
        pins[name] = dict(bytes=len(data), sha256=artifact.hash)
    report = json.loads((output / 'report.json').read_bytes())
    assert report['task_id'] == task.id and report['entry_SHA256'] == plan['entry_SHA256']
    assert report['worker'] == task.data.to_dict()['last_worker']
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), task_id=task.id,
                  task_status=status, report_status=report['status'], worker=report['worker'], files=pins,
                  all_registered_artifacts_full_SHA_read_back_on112=True,
                  numerical_execution=False, actual_teacher_namespace_qualified=False, automatic_retry=False)
    save(output / 'readback-proof.json', result)
    print(json.dumps(dict(result=result, report=report)))


if __name__ == '__main__':
    main()
