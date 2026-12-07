"""Synthetic child-isolation admission on an idle four-card A100 worker."""
from pathlib import Path
import base64
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

SOURCES = __SOURCES_JSON__
DEST = 'http://10.100.34.118:8081'
WORKERS = {'10.100.34.18-A100:gpu0,1,2,3': {0, 1, 2, 3},
           '10.100.34.18-A100:gpu4,5,6,7': {4, 5, 6, 7}}


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def run(command):
    return subprocess.check_output(command, text=True, timeout=30)


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name='teacher1337 A100 child isolation synthetic admission 20261110',
        reuse_last_task_id=False, auto_connect_frameworks=False,
        auto_connect_arg_parser=False, output_uri=DEST)
    report = dict(started=datetime.datetime.now().astimezone().isoformat(), task_id=task.id,
                  worker=os.environ.get('CLEARML_WORKER_ID'),
                  entry_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  kernel=platform.release(), python=sys.executable,
                  synthetic_only=True, teacher_data_opened=False, numeric_oracle_called=False,
                  new_resource_caps=False, CUDA_disabled=False,
                  host_security_policy_modified=False, extra_privileges_requested=False,
                  actual_teacher_namespace_qualified=False, automatic_retry=False)
    root = None
    failure = None
    report_path = Path.cwd() / ('child-isolation-' + task.id + '.json')
    try:
        worker = report['worker']
        assert worker in WORKERS and os.geteuid() == 0
        tree = ET.fromstring(run(['nvidia-smi', '-q', '-x']))
        rows = [dict(uuid=g.findtext('uuid'), minor=int(g.findtext('minor_number')),
                     name=g.findtext('product_name')) for g in tree.findall('gpu')]
        assert len(rows) == len({r['uuid'] for r in rows}) == 4
        assert {r['minor'] for r in rows} == WORKERS[worker]
        assert all('A100' in r['name'] for r in rows)
        busy = set(run(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']).splitlines())
        assert not busy.intersection(r['uuid'] for r in rows)
        base = Path('/clearml_agent_cache')
        assert base.is_dir() and not base.is_symlink()
        assert shutil.disk_usage(base).free > 8 * 1024**3 + 32 * 1024**2
        root = base / ('rbf1337-child-isolation-' + task.id)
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
            assert hashlib.sha256(path.read_bytes()).hexdigest() == spec['sha256']
        report.update(gpus=rows, free_bytes=shutil.disk_usage(base).free,
                      CPU_affinity_observed=sorted(os.sched_getaffinity(0)),
                      cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
                      memory_max=Path('/sys/fs/cgroup/memory.max').read_text().strip())
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        command = [sys.executable, '-B', str(controls / 'probe_child_restrictions.py'),
                   'parent', '--root', str(root / 'attempt-once'),
                   '--helper', str(controls / 'restrict_numerical_child.py')]
        result = subprocess.run(command, capture_output=True, close_fds=True,
                                env=env, timeout=90)
        for suffix, raw in [('stdout', result.stdout), ('stderr', result.stderr)]:
            (root / ('parent.' + suffix + '.log')).write_bytes(raw)
        report['actual_probe_parent_exit_code'] = result.returncode
        assert result.returncode == 0, result.stderr.decode(errors='replace')[-6000:]
        child_root = root / 'attempt-once'
        proof = json.loads((child_root / 'probe-result.json').read_bytes())
        checks = json.loads((child_root / 'output/synthetic-child-result.json').read_bytes())
        restrictions = json.loads((child_root / 'child.stderr.log').read_text())['child_restrictions']
        assert proof['actual_child_returncode'] == 0
        assert proof['input_SHA_before'] == proof['input_SHA_after']
        assert proof['helper_SHA256'] == SOURCES['restrict_numerical_child.py']['sha256']
        assert proof['probe_SHA256'] == SOURCES['probe_child_restrictions.py']['sha256']
        assert len(checks['checks']) == 14 and all(v['denied'] is True for v in checks['checks'].values())
        assert checks['input_readable'] and checks['output_write_allowed'] and checks['UNIX_socketpair_allowed']
        assert len(checks['fork_pool']) == 2
        assert restrictions['landlock_abi'] >= 3 and restrictions['after']['NoNewPrivs'] == '1'
        assert restrictions['after']['Seccomp'] == '2'
        assert all(int(restrictions['after'][k], 16) == 0 for k in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb'))
        report.update(status='synthetic_child_isolation_passed', proof=proof,
                      child_checks=checks, restrictions=restrictions,
                      real_sequence_admitted=False)
    except BaseException as exc:
        failure = exc
        report.update(status='failed_preserve_no_retry', error_type=type(exc).__name__, error=str(exc))
    finally:
        report['finished'] = datetime.datetime.now().astimezone().isoformat()
        write(report_path, report)
        files = [('report.json', report_path)]
        if root:
            files.extend((p.relative_to(root).as_posix().replace('/', '__'), p)
                         for p in sorted(root.rglob('*')) if p.is_file())
        for name, path in files:
            assert path.stat().st_size < 1024**2
            assert task.upload_artifact(name, artifact_object=str(path), delete_after_upload=False,
                                        wait_on_upload=True, retries=0)
    if failure is not None:
        raise failure
    task.close()


if __name__ == '__main__':
    main()
