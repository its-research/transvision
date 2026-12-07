"""Publish one explicitly authorized isolation probe after a fresh physical gate."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SHA = '493f447ee2e5ea9ec844971642a8a7c0eff8c4e11e8dd40527c98ff3554f8d20'
API = 'http://10.100.35.118:8008'
DEST = 'http://10.100.34.118:8081'
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


def authority(g):
    assert g['approved'] is True and g['actual_human_reply'].strip()
    assert g['scope'] == '0008-A100-policy-readonly-once'
    assert g['entry_sha256'] == SHA and g['entry_bytes'] == 3996
    assert g['API'] == API and g['destination'] == DEST
    assert type(g['attempts']) is int and g['attempts'] == 1
    for k in ('automatic_retry', 'numerical_execution', 'extra_privileges', 'modify_existing_tasks'):
        assert g[k] is False


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    ap = argparse.ArgumentParser()
    ap.add_argument('--authorization', type=Path, required=True)
    a = ap.parse_args()
    authority(json.loads(a.authorization.read_bytes()))
    raw = (ROOT / 'probe_namespace_policy_readonly.py').read_bytes()
    assert len(raw) == 3996 and hashlib.sha256(raw).hexdigest() == SHA
    gate_path = Path('/home/lbin/rbf-teacher1337-four-A100-route-preparation-20261109/dispatch_once.py')
    assert hashlib.sha256(gate_path.read_bytes()).hexdigest() == 'add6d203d69efd4417946ccfbc8288c672163692a4ba4b30037d8adde3e64256'
    spec = importlib.util.spec_from_file_location('frozen_physical_gate', gate_path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    os.environ['CLEARML_API_HOST'] = API
    os.environ['CLEARML_FILES_HOST'] = DEST
    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()
    def fresh():
        return gate.gate(gate.api(session, 'workers', 'get_all', {})['workers'],
                         gate.api(session, 'queues', 'get_all', {})['queues'],
                         datetime.datetime.now(datetime.timezone.utc))
    state = dict(candidates=fresh(), task_id=None, stage='create_requested',
                 entry_sha256=SHA, automatic_retry=False)
    attempt = ROOT / 'policy-attempt.json'
    with attempt.open('x') as f:
        json.dump(state, f, indent=2)
    def save():
        attempt.write_text(json.dumps(state, indent=2))
    try:
        task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
            task_name='teacher1337 0008 own policy readonly once',
            task_type=Task.TaskTypes.testing, detect_repository=False)
        state['task_id'] = task.id
        save()
        script = dict(repository='', entry_point='probe_namespace_policy_readonly.py',
            working_dir='.', diff=raw.decode(), requirements={'pip': 'clearml==2.1.5'}, binary='python')
        container = dict(image=IMAGE, setup_shell_script='', arguments=
            '-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility')
        gate.api(session, 'tasks', 'edit', dict(task=task.id, script=script, container=container))
        task.output_uri = DEST
        task.reload()
        assert task.data.script.diff == raw.decode() and task.data.to_dict()['container'] == container
        state['candidates'] = fresh()
        state['stage'] = 'enqueue_requested'
        save()
        Task.enqueue(task, queue_id=gate.QUEUE)
        state['stage'] = 'submitted'
        save()
    except BaseException as exc:
        state.update(stage='failed_preserve_no_retry', error=repr(exc))
        save()
        raise
    print(json.dumps(state))


if __name__ == '__main__':
    main()
