"""Single synthetic probe dispatch/readback; the original physical gate remains.

No real numerical sequence is dispatched by this entry. A busy A100 gate causes
a read-only hold, without creating a task or consuming an execution attempt.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
ENTRY_SHA = '75a62c90c2867854116f35548bcda6d764433a74048b6591d6da7c5062116be2'
ENTRY_BYTES = 24418
GATE_PATH = Path('/home/lbin/rbf-teacher1337-four-A100-route-preparation-20261109/dispatch_once.py')
GATE_SHA = 'add6d203d69efd4417946ccfbc8288c672163692a4ba4b30037d8adde3e64256'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preflight', 'launch', 'collect'])
    args = parser.parse_args()
    plan = json.loads((ROOT / 'a100-child-isolation-plan.json').read_bytes())
    entry = ROOT / plan['entry']
    raw = entry.read_bytes()
    assert len(raw) == plan['entry_bytes'] == ENTRY_BYTES
    assert sha(entry) == plan['entry_SHA256'] == ENTRY_SHA
    assert plan['synthetic_only'] is True and plan['numerical_execution'] is False
    assert plan['extra_privileges'] is False and plan['existing_tasks_modified'] is False
    assert sha(GATE_PATH) == GATE_SHA
    spec = importlib.util.spec_from_file_location('original_physical_A100_gate', GATE_PATH)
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
        return gate.gate(workers, queues, datetime.datetime.now(datetime.timezone.utc))
    attempt = ROOT / 'a100-child-isolation-attempt.json'
    if args.mode != 'collect':
        try:
            candidates = fresh()
        except AssertionError as exc:
            print(json.dumps(dict(status='hold_original_physical_gate', reason=str(exc),
                                  Task_created=False, numerical_execution=False)))
            return
        if args.mode == 'preflight':
            print(json.dumps(dict(status='physical_gate_passed', candidates=candidates,
                                  entry_SHA256=ENTRY_SHA, Task_created=False)))
            return
        state = dict(at=datetime.datetime.now().astimezone().isoformat(), candidates=candidates,
                     stage='create_requested', task_id=None, automatic_retry=False,
                     entry_SHA256=ENTRY_SHA, numerical_execution=False,
                     authorization_instruction=plan['actual_user_instruction'])
        save(attempt, state)
        def record():
            attempt.write_text(json.dumps(state, indent=2) + '\n')
        try:
            task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                task_name='teacher1337 A100 child isolation synthetic admission 20261110',
                task_type=Task.TaskTypes.testing, detect_repository=False)
            state['task_id'] = task.id
            record()
            script = dict(repository='', entry_point=plan['entry'], working_dir='.', diff=raw.decode(),
                          requirements={'pip': 'clearml==2.1.5'}, binary='python')
            container = dict(image=plan['image'], setup_shell_script='', arguments=
                '-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility')
            gate.api(session, 'tasks', 'edit', dict(task=task.id, script=script, container=container))
            task.output_uri = plan['destination']
            task.reload()
            assert task.data.script.diff == raw.decode() and task.data.to_dict()['container'] == container
            state['candidates'] = fresh()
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
    assert status in ('completed', 'failed', 'stopped'), 'Wait for this existing task; never resubmit'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == ENTRY_SHA
    assert task.data.to_dict()['container']['image'] == plan['image']
    output = ROOT / 'a100-child-isolation-readback-once'
    output.mkdir(exist_ok=False)
    from urllib.parse import urlsplit
    import requests
    pins = {}
    for key, artifact in sorted(task.artifacts.items()):
        assert Path(key).name == key and key not in ('.', '..')
        assert 0 <= artifact.size < 1024**2
        url = urlsplit(artifact.url)
        assert url.scheme == 'http' and url.netloc == '10.100.34.118:8081'
        with requests.get(artifact.url, stream=True, allow_redirects=False, timeout=(15, 90),
                          headers=Session().add_auth_headers({'Accept-Encoding': 'identity'})) as response:
            assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') == 'identity'
            response.raw.decode_content = False
            data = response.raw.read(artifact.size + 1)
            assert len(data) == artifact.size and response.raw.read(1) == b''
        assert hashlib.sha256(data).hexdigest() == artifact.hash
        path = output / key
        with path.open('xb') as stream:
            stream.write(data)
        assert sha(path) == artifact.hash
        pins[key] = dict(bytes=len(data), sha256=artifact.hash)
    report = json.loads((output / 'report.json').read_bytes())
    assert report['task_id'] == task.id and report['entry_SHA256'] == ENTRY_SHA
    assert report['worker'] == task.data.to_dict()['last_worker']
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), task_id=task.id,
                  task_status=status, report_status=report['status'], files=pins,
                  all_registered_artifacts_full_SHA_read_back_on112=True,
                  numerical_execution=False, actual_teacher_namespace_qualified=False,
                  full46_accepted=False, automatic_retry=False)
    save(output / 'readback-proof.json', result)
    print(json.dumps(result))
    assert status == 'completed' and report['status'] == 'synthetic_child_isolation_passed'
    assert report['actual_probe_parent_exit_code'] == report['proof']['actual_child_returncode'] == 0


if __name__ == '__main__':
    main()
