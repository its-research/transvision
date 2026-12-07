"""Read only this container's isolation policy; no namespace operations or GPU compute."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

DEST = 'http://10.100.34.118:8081'
WORKERS = {'10.100.34.18-A100:gpu0,1,2,3': {0, 1, 2, 3},
           '10.100.34.18-A100:gpu4,5,6,7': {4, 5, 6, 7}}
STATUS_FIELDS = {'Uid', 'Gid', 'CapInh', 'CapPrm', 'CapEff', 'CapBnd',
                 'CapAmb', 'NoNewPrivs', 'Seccomp', 'Seccomp_filters'}
PATHS = ('/proc/self/attr/current', '/proc/self/uid_map', '/proc/self/gid_map',
         '/proc/sys/kernel/unprivileged_userns_clone',
         '/proc/sys/kernel/apparmor_restrict_unprivileged_userns',
         '/proc/sys/user/max_user_namespaces', '/proc/sys/user/max_mnt_namespaces',
         '/proc/sys/user/max_net_namespaces')


def selected_status(text):
    result = {}
    for line in text.splitlines():
        key, sep, value = line.partition(':')
        if sep and key in STATUS_FIELDS:
            assert key not in result
            result[key] = value.strip()
    assert 'Seccomp' in result and 'CapEff' in result
    return result


def observed(path):
    try:
        with open(path, 'r') as f:
            value = f.read(4097)
        assert len(value) <= 4096
        return dict(available=True, value=value.strip())
    except OSError as exc:
        return dict(available=False, errno=exc.errno)


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name='0008 A100 own container isolation policy readonly once',
        reuse_last_task_id=False, auto_connect_frameworks=False,
        auto_connect_arg_parser=False, output_uri=DEST)
    report = dict(task_id=task.id, worker=os.environ.get('CLEARML_WORKER_ID'),
        entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        numerical_execution=False, namespace_operation=False, extra_privileges=False,
        model_or_database_read=False, existing_tasks_modified=False, automatic_retry=False)
    error = None
    try:
        worker = report['worker']
        assert worker in WORKERS
        result = subprocess.run(['nvidia-smi', '-q', '-x'], check=True,
            capture_output=True, text=True, timeout=30)
        tree = ET.fromstring(result.stdout)
        gpus = [dict(uuid=g.findtext('uuid'), minor=int(g.findtext('minor_number')),
            name=g.findtext('product_name')) for g in tree.findall('gpu')]
        assert len(gpus) == 4 and len({g['uuid'] for g in gpus}) == 4
        assert {g['minor'] for g in gpus} == WORKERS[worker]
        assert all('A100' in g['name'] for g in gpus)
        busy = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid',
            '--format=csv,noheader'], check=True, capture_output=True, text=True, timeout=30)
        assert not set(busy.stdout.splitlines()).intersection(g['uuid'] for g in gpus)
        report.update(gpus=gpus, status_fields=selected_status(Path('/proc/self/status').read_text()),
            policy_files={p: observed(p) for p in PATHS},
            status='readonly_observation_complete', isolation_admitted=False,
            precise_denial_cause_proven=False)
    except BaseException as exc:
        error = exc
        report.update(status='failed_preserve_no_retry', error=repr(exc))
    finally:
        report['finished'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        path = Path.cwd() / ('policy-' + task.id + '.json')
        with path.open('x') as f:
            json.dump(report, f, indent=2)
        assert task.upload_artifact('policy', artifact_object=str(path), wait_on_upload=True,
            delete_after_upload=False, retries=0)
    if error is not None:
        raise error
    task.close()


if __name__ == '__main__':
    main()
