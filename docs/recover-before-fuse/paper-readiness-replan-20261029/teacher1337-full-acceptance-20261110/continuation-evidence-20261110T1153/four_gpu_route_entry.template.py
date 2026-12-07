"""Resource observation and synthetic child restrictions; no teacher payload."""
from pathlib import Path
import base64
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

SOURCES = __SOURCES_JSON__
PROFILE = __PROFILE_JSON__
DEST = 'http://10.100.34.118:8081'


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError as exc:
        return dict(unavailable=type(exc).__name__)


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, (args[0], result.stderr[-2000:])
    return result.stdout


def resource_observation():
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        a, b = line.split(' - ', 1)
        left, right = a.split(), b.split()
        mounts.append(dict(mountpoint=left[4].replace('\\040', ' '),
                           filesystem=right[0], options=left[5]))
    disks = []
    for path in map(Path, ['/', '/tmp', '/dev/shm', '/clearml_agent_cache']):
        if not path.exists():
            continue
        resolved = path.resolve()
        matches = [m for m in mounts if resolved == Path(m['mountpoint']) or resolved.is_relative_to(m['mountpoint'])]
        mount = max(matches, key=lambda m: len(Path(m['mountpoint']).parts))
        usage = shutil.disk_usage(path)
        disks.append(dict(path=str(path), resolved=str(resolved), device=path.stat().st_dev,
                          free_bytes=usage.free, total_bytes=usage.total, mount=mount,
                          native_disk_candidate=mount['filesystem'] in ('ext4', 'xfs', 'btrfs')))
    versions = {}
    for name in ['numpy', 'scipy', 'torch', 'clearml']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(CPU=dict(logical_count=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)),
                         load_average=list(os.getloadavg()),
                         cgroup={p: read(p) for p in ['/proc/self/cgroup', '/sys/fs/cgroup/cpu.max',
                            '/sys/fs/cgroup/cpuset.cpus.effective', '/sys/fs/cgroup/cpu/cpu.cfs_quota_us',
                            '/sys/fs/cgroup/cpu/cpu.cfs_period_us']}),
                memory=dict(meminfo=read('/proc/meminfo'), pressure=read('/proc/pressure/memory'),
                            cgroup={p: read(p) for p in ['/sys/fs/cgroup/memory.max',
                              '/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.events',
                              '/sys/fs/cgroup/memory/memory.limit_in_bytes',
                              '/sys/fs/cgroup/memory/memory.usage_in_bytes']}),
                filesystems=disks, runtime=dict(python=platform.python_version(), packages=versions,
                    machine=platform.machine(), kernel=platform.release(), executable=sys.executable),
                logical_namespace_exists={p: Path(p).exists() for p in
                    ['/Volumes/Data/test/recover-before-fuse', '/inputs', '/sample', '/job',
                     '/runtime', '/output', '/factor-source', '/reference']})


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name=PROFILE['task_name'], reuse_last_task_id=False,
        auto_connect_frameworks=False, auto_connect_arg_parser=False, output_uri=DEST)
    report = dict(started=datetime.datetime.now().astimezone().isoformat(), task_id=task.id,
                  worker=os.environ.get('CLEARML_WORKER_ID'), profile=PROFILE['key'],
                  entry_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  synthetic_only=True, teacher_data_opened=False, numeric_oracle_called=False,
                  new_resource_caps=False, CUDA_disabled=False,
                  host_security_policy_modified=False, extra_privileges_requested=False,
                  actual_teacher_namespace_qualified=False, automatic_retry=False)
    report_path = Path.cwd() / ('four-card-route-' + task.id + '.json')
    root = None
    error = None
    try:
        report.update(resource_observation())
        worker = report['worker']
        assert worker in PROFILE['workers'] and os.geteuid() == 0
        tree = ET.fromstring(command(['nvidia-smi', '-q', '-x']))
        rows = [dict(uuid=g.findtext('uuid'), minor=int(g.findtext('minor_number')),
                     name=g.findtext('product_name'), total_memory=g.findtext('fb_memory_usage/total'),
                     used_memory=g.findtext('fb_memory_usage/used')) for g in tree.findall('gpu')]
        text = command(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'])
        processes = []
        for line in text.splitlines():
            if line.strip():
                parts = [x.strip() for x in line.split(',')]
                assert len(parts) == 3
                processes.append(dict(uuid=parts[0], pid=int(parts[1]), used_memory=parts[2]))
        report.update(gpus=rows, compute_processes=processes)
        assert len(rows) == len({r['uuid'] for r in rows}) == 4
        assert {r['minor'] for r in rows} == set(PROFILE['workers'][worker])
        assert all(PROFILE['GPU_name_contains'] in r['name'] and r['uuid'].startswith('GPU-') for r in rows)
        assert not {p['uuid'] for p in processes}.intersection(r['uuid'] for r in rows)
        report['physical_four_card_group_idle_at_observation'] = True
        base = Path('/clearml_agent_cache')
        assert base.is_dir() and not base.is_symlink()
        assert shutil.disk_usage(base).free > 8 * 1024**3 + 32 * 1024**2
        root = base / ('rbf1337-four-card-synthetic-' + task.id)
        root.mkdir(mode=0o755, exist_ok=False)
        root.chmod(0o755)
        controls = root / 'controls'
        controls.mkdir(mode=0o755)
        for name, spec in SOURCES.items():
            assert Path(name).name == name and name.endswith('.py')
            raw = base64.b64decode(spec['base64'], validate=True)
            assert len(raw) == spec['bytes'] and hashlib.sha256(raw).hexdigest() == spec['sha256']
            path = controls / name
            with path.open('xb') as stream:
                stream.write(raw)
            path.chmod(0o444)
        result = subprocess.run([sys.executable, '-B', str(controls / 'probe_child_restrictions.py'),
                   'parent', '--root', str(root / 'attempt-once'),
                   '--helper', str(controls / 'restrict_numerical_child.py')],
                   capture_output=True, close_fds=True, timeout=90,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        for suffix, raw in [('stdout', result.stdout), ('stderr', result.stderr)]:
            with (root / ('parent.' + suffix + '.log')).open('xb') as stream:
                stream.write(raw)
        report['actual_probe_parent_exit_code'] = result.returncode
        assert result.returncode == 0, result.stderr.decode(errors='replace')[-6000:]
        child = root / 'attempt-once'
        proof = json.loads((child / 'probe-result.json').read_bytes())
        checks = json.loads((child / 'output/synthetic-child-result.json').read_bytes())
        restrictions = json.loads((child / 'child.stderr.log').read_text())['child_restrictions']
        assert proof['actual_child_returncode'] == 0 and proof['input_SHA_before'] == proof['input_SHA_after']
        assert proof['helper_SHA256'] == SOURCES['restrict_numerical_child.py']['sha256']
        assert proof['probe_SHA256'] == SOURCES['probe_child_restrictions.py']['sha256']
        assert len(checks['checks']) == 14 and all(v['denied'] is True for v in checks['checks'].values())
        assert checks['input_readable'] and checks['output_write_allowed'] and checks['UNIX_socketpair_allowed']
        assert len(checks['fork_pool']) == 2
        assert restrictions['landlock_abi'] >= 3 and restrictions['after']['NoNewPrivs'] == '1'
        assert restrictions['after']['Seccomp'] == '2'
        assert all(int(restrictions['after'][k], 16) == 0 for k in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb'))
        report.update(status='synthetic_child_isolation_passed', proof=proof, child_checks=checks,
                      restrictions=restrictions, real_sequence_admitted=False)
    except BaseException as exc:
        error = exc
        report.update(status='failed_preserve_no_retry', error_type=type(exc).__name__, error=str(exc))
    finally:
        report['finished'] = datetime.datetime.now().astimezone().isoformat()
        save(report_path, report)
        files = [('report.json', report_path)]
        if root:
            files.extend((p.relative_to(root).as_posix().replace('/', '__'), p)
                         for p in sorted(root.rglob('*')) if p.is_file())
        for name, path in files:
            assert path.stat().st_size < 1024**2
            assert task.upload_artifact(name, artifact_object=str(path), delete_after_upload=False,
                                        wait_on_upload=True, retries=0)
    if error is not None:
        raise error
    task.close()


if __name__ == '__main__':
    main()
