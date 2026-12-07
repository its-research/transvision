"""Single explicitly authorized container-policy relaxation; toy isolation test only."""
import datetime
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET

DEST = 'http://10.100.34.118:8081'
WORKERS = {'10.100.34.18-A100:gpu0,1,2,3': {0, 1, 2, 3},
           '10.100.34.18-A100:gpu4,5,6,7': {4, 5, 6, 7}}
PAYLOAD = b'0008 namespace admission only\n'


def validate_child(value):
    assert value['read_only_write_errno'] == errno.EROFS
    assert value['exact_original_control_bytes'] is True
    assert value['network_namespace_differs'] is True
    assert value['mount_namespace_differs'] is True
    assert value['network_interfaces'] == ['lo']
    assert value['numeric_executed'] is False
    assert value['resource_limits_added'] is False


def child(root, parent_net, parent_mount):
    # Called only inside a newly created user/mount/network namespace.
    assert sys.platform == 'linux' and not sys.flags.optimize
    root = Path(root)
    assert str(root).startswith('/clearml_agent_cache/rbf0008-isolation-')
    assert not any(p.is_symlink() for p in (root, *root.parents))
    subprocess.run(['mount', '--make-rprivate', '/'], check=True)
    source, target = root / 'source', root / 'read-only-target'
    subprocess.run(['mount', '--bind', str(source), str(target)], check=True)
    subprocess.run(['mount', '-o', 'remount,bind,ro', str(target)], check=True)
    error = None
    try:
        with (target / 'must-not-write').open('xb') as f:
            f.write(b'x')
    except OSError as exc:
        error = exc.errno
    value = dict(read_only_write_errno=error,
        exact_original_control_bytes=(target / 'control.txt').read_bytes() == PAYLOAD,
        network_namespace_differs=os.readlink('/proc/self/ns/net') != parent_net,
        mount_namespace_differs=os.readlink('/proc/self/ns/mnt') != parent_mount,
        network_interfaces=sorted(name for _, name in socket.if_nameindex()),
        numeric_executed=False, resource_limits_added=False)
    validate_child(value)
    print(json.dumps(value), flush=True)


def run(command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=30).stdout


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name='teacher1337 0008 single container relaxed policy isolation test',
        reuse_last_task_id=False, auto_connect_frameworks=False,
        auto_connect_arg_parser=False, output_uri=DEST)
    worker = os.environ.get('CLEARML_WORKER_ID')
    report = dict(task_id=task.id, worker=worker,
        entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        started=datetime.datetime.now().astimezone().isoformat(),
        numeric_executed=False, model_or_database_read=False,
        extra_privileges_requested=True, automatic_retry=False,
        requested_security_options=['seccomp=unconfined', 'apparmor=unconfined'],
        privileged_container_requested=False, additional_capabilities_requested=False)
    report_path = Path.cwd() / ('namespace-' + task.id + '.json')
    extra = []
    failure = None
    try:
        assert worker in WORKERS
        status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
        policy = dict(seccomp=status['Seccomp'].strip(), capabilities=status['CapEff'].strip(),
            apparmor=Path('/proc/self/attr/current').read_text().strip())
        report['observed_policy'] = policy
        assert policy == dict(seccomp='0', capabilities='00000000a80425fb', apparmor='unconfined')
        tree = ET.fromstring(run(['nvidia-smi', '-q', '-x']))
        gpus = [dict(uuid=g.findtext('uuid'), minor=int(g.findtext('minor_number')),
                     name=g.findtext('product_name')) for g in tree.findall('gpu')]
        assert len(gpus) == 4 and len({g['uuid'] for g in gpus}) == 4
        assert {g['minor'] for g in gpus} == WORKERS[worker]
        assert all('A100' in g['name'] for g in gpus)
        busy = set(run(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']).splitlines())
        assert not busy.intersection(g['uuid'] for g in gpus)
        parent = Path('/clearml_agent_cache')
        assert parent.is_dir() and not parent.is_symlink()
        assert shutil.disk_usage(parent).free > 8 * 1024**3 + 32 * 1024**2
        root = parent / ('rbf0008-isolation-' + task.id)
        root.mkdir(exist_ok=False)
        (root / 'source').mkdir(); (root / 'read-only-target').mkdir()
        (root / 'source/control.txt').write_bytes(PAYLOAD)
        net, mount = os.readlink('/proc/self/ns/net'), os.readlink('/proc/self/ns/mnt')
        cmd = ['unshare', '--user', '--map-root-user', '--mount', '--net', '--fork',
               sys.executable, '-B', str(Path(__file__).resolve()), '--namespace-child', str(root), net, mount]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        for name, text in [('stdout.log', result.stdout), ('stderr.log', result.stderr)]:
            p = root / name; p.write_text(text); extra.append(p)
        report.update(gpus=gpus, child_exit_code=result.returncode,
            CPU_affinity_observed=sorted(os.sched_getaffinity(0)),
            cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
            memory_max=Path('/sys/fs/cgroup/memory.max').read_text().strip())
        assert result.returncode == 0, 'isolation unavailable; no privilege escalation or automatic retry'
        value = json.loads(result.stdout)
        validate_child(value)
        assert os.readlink('/proc/self/ns/net') == net and os.readlink('/proc/self/ns/mnt') == mount
        assert (root / 'source/control.txt').read_bytes() == PAYLOAD
        report.update(status='isolation_admission_passed', child=value,
            actual_original_namespace_not_yet_admitted=True, full_output_capacity_admitted=False)
    except BaseException as exc:
        failure = exc
        report.update(status='failed_preserve_no_retry', error_type=type(exc).__name__, error=str(exc))
    finally:
        report['finished'] = datetime.datetime.now().astimezone().isoformat()
        with report_path.open('x') as f:
            json.dump(report, f, indent=2)
        for path in [report_path, *extra]:
            assert task.upload_artifact(path.name, artifact_object=str(path),
                delete_after_upload=False, wait_on_upload=True, retries=0)
    if failure is not None:
        raise failure
    task.close()


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == '--namespace-child':
        child(*sys.argv[2:])
    else:
        main()
