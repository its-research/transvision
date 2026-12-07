"""Full registered artifact readback on Linux; never imply scientific acceptance."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request
from urllib.parse import urlsplit
from dispatch_policy_once import SHA, API, DEST
from probe_namespace_policy_readonly import WORKERS, STATUS_FIELDS, PATHS


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def validate(report, task_id, worker):
    assert report[task_id] == task_id and report[worker] == worker
    assert report[entry_sha256] == SHA
    for key in (numerical_execution, namespace_operation, extra_privileges, model_or_database_read, existing_tasks_modified, automatic_retry):
        assert report[key] is False
    assert report[status] == readonly_observation_complete
    assert report[isolation_admitted] is False and report[precise_denial_cause_proven] is False
    fields = report[status_fields]
    assert set(fields) <= STATUS_FIELDS and {Seccomp, CapEff} <= set(fields)
    assert set(report[policy_files]) == set(PATHS)
    for value in report[policy_files].values():
        assert type(value[available]) is bool
        if value[available]:
            assert set(value) == {available, value} and isinstance(value[value], str) and len(value[value]) <= 4096
        else:
            assert set(value) == {available, errno} and type(value[errno]) is int
    gpus = report[gpus]
    assert len(gpus) == 4 and len({g[uuid] for g in gpus}) == 4
    assert {g[minor] for g in gpus} == WORKERS[worker]
    assert all(A100 in g[name] for g in gpus)


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    root = Path(__file__).resolve().parent
    os.environ['CLEARML_API_HOST'] = API
    os.environ['CLEARML_FILES_HOST'] = DEST
    from clearml import Task
    from clearml.backend_api.session import Session
    state = json.loads((root / 'policy-attempt.json').read_bytes())
    task = Task.get_task(task_id=state['task_id'])
    task.reload()
    status = str(task.status)
    if status not in ('completed', 'failed', 'stopped'):
        print(json.dumps(dict(task=task.id, status=status, waiting=True)))
        return
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == SHA
    worker = task.data.last_worker
    assert worker in WORKERS
    out = root / 'policy-terminal-readback-once'
    out.mkdir(exist_ok=False)
    (out / 'platform.json').write_text(json.dumps(dict(task=task.id, status=status,
        worker=worker, started=str(task.data.started), completed=str(task.data.completed),
        artifacts=list(task.artifacts)), indent=2))
    report_key = 'namespace-' + task.id + '.json'
    expected = {report_key, 'stdout.log', 'stderr.log'}
    assert set(task.artifacts) <= expected
    records = {}
    headers = Session().add_auth_headers({'Accept-Encoding': 'identity'})
    for name, artifact in task.artifacts.items():
        u = urlsplit(artifact.url)
        assert u.scheme == 'http' and u.netloc == '10.100.34.118:8081'
        assert 0 <= artifact.size <= 2 * 1024**2
        req = urllib.request.Request(artifact.url, headers=headers)
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=60) as r:
            assert r.status == 200
            raw = r.read(artifact.size + 1)
        assert len(raw) == artifact.size and hashlib.sha256(raw).hexdigest() == artifact.hash
        target = out / name
        target.write_bytes(raw)
        assert hashlib.sha256(target.read_bytes()).hexdigest() == artifact.hash
        records[name] = dict(bytes=len(raw), sha256=artifact.hash)
    (out / 'artifacts-readback.json').write_text(json.dumps(records, indent=2))
    qualified = False
    if status == 'completed':
        assert set(records) == expected
        report = json.loads((out / report_key).read_bytes())
        validate(report, task.id, worker)
        assert json.loads((out / 'stdout.log').read_bytes()) == report['child']
        qualified = True
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(), task=task.id,
        status=status, readonly_policy_observation_passed=qualified, artifacts=records,
        scientific_acceptance=False, full_output_capacity_admitted=False, automatic_retry=False)
    (out / 'complete-readback.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
