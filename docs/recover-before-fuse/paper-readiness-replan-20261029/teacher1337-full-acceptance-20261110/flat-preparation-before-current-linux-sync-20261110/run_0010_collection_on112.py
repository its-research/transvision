"""Once-only Linux collection of the two existing 0010 result components."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
COLLECTOR = ROOT / 'collect_0010_composite.py'
COLLECTOR_SHA = '2465487df0086fba82ac11f9a935459a93ca6775199fc54715dc7590b5031811'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
NAME = 'rbf0010-composite-collection-20261110'
DESTINATION = ROOT / '0010-composite-collection-container-output'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def ordinary(path):
    path = Path(path).absolute()
    assert path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), str(path)
    return path


def plan():
    previous = json.loads((ROOT / '0094-collection-launch-plan.json').read_bytes())
    assert previous['image'] == IMAGE and previous['user'] == '1000:1000'
    infrastructure = {'/var/run/docker.sock', '/usr/local/bin/docker', '/clearml-config', '/sdk'}
    mounts = [dict(m) for m in previous['mounts'] if m['destination'] in infrastructure]
    assert {m['destination'] for m in mounts} == infrastructure
    assert all(m['readonly'] is True for m in mounts)
    sources = [ROOT, Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029'),
               Path('/home/lbin/rbf-original1337-0010-factor-origin-repair-once-20261101'),
               Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace'),
               Path('/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106'),
               Path('/home/lbin/rbf-0010-source7-composite-condition-candidate-20261101'),
               Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/0010/sequence-0.compact.sqlite.gz')]
    mounts.extend(dict(source=str(p), destination=str(p), readonly=True) for p in sources)
    mounts.append(dict(source=str(DESTINATION), destination=str(DESTINATION), readonly=False))
    environment = dict(previous['environment'], TMPDIR=str(DESTINATION / 'tmp'), PYTHONDONTWRITEBYTECODE='1')
    return dict(image=IMAGE, user='1000:1000', group_add=previous['group_add'],
                network_mode=previous['network_mode'], mounts=mounts, environment=environment,
                collector_SHA256=COLLECTOR_SHA, container_name=NAME,
                args=[str(COLLECTOR), '--output', str(DESTINATION / 'collection-once')],
                original_failed_attempt_preserved=True, numerical_reexecution=False, automatic_retry=False)


def preflight(p):
    assert sha(ordinary(COLLECTOR)) == COLLECTOR_SHA
    receiver_path = ROOT / 'verify_original7_once.py'
    assert sha(receiver_path) == 'cbc312577f6245c707e0c0ddeee7b6e08d1b3e7cafb0ed51ee7698b94baf5afc'
    spec = importlib.util.spec_from_file_location('original7_receiver_prerequisite', receiver_path)
    receiver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(receiver)
    predecessor = receiver.prior24()
    source_path = ordinary(ROOT / 'source7-0010-once/complete-source-seven.json')
    client_path = ordinary(ROOT / '0010-source-client-terminal.json')
    source = json.loads(source_path.read_bytes())
    client = json.loads(client_path.read_bytes())
    assert source['all7_full_source_SHA_passed_on112'] is True and source['exact_EOF'] is True
    assert type(client['actual_client_exit_code']) is int and client['actual_client_exit_code'] == 0
    assert client['source_metadata_stable'] is True and client['source_before_metadata'] == client['source_after_metadata']
    assert client['send_error'] is None and client['metadata_error'] is None
    assert not DESTINATION.exists()
    assert NAME not in subprocess.check_output(['docker', 'ps', '-a', '--format', '{{.Names}}'], text=True).splitlines()
    for m in p['mounts']:
        if m['readonly']:
            ordinary(m['source'])
    v = os.statvfs(ROOT)
    free = v.f_bavail * v.f_frsize
    assert free > 8 * 1024**3 + 32 * 1024**2
    return dict(at=datetime.datetime.now().astimezone().isoformat(), predecessor=predecessor,
                source7_SHA256=sha(source_path), client_SHA256=sha(client_path),
                free_bytes=free, numerical_reexecution=False)


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'preflight', 'launch', 'finish'])
    args = parser.parse_args()
    p = plan()
    if args.mode == 'prepare':
        assert sha(COLLECTOR) == COLLECTOR_SHA
        save(ROOT / '0010-composite-collection-launch-plan.json', p)
        print(json.dumps(dict(prepared=True, predecessor24_required=True, source7_required=True,
                              numerical_execution=False, original_failure_preserved=True)))
        return
    if args.mode in ('preflight', 'launch'):
        admission = preflight(p)
        if args.mode == 'preflight':
            print(json.dumps(admission))
            return
        command = ['docker', 'run', '--detach', '--restart=no', '--pull=never', '--read-only',
                   '--user', p['user'], '--name', NAME, '--network', p['network_mode']]
        for group in p['group_add']:
            command += ['--group-add', group]
        for m in p['mounts']:
            command += ['--mount', 'type=bind,source=' + m['source'] + ',target=' + m['destination'] +
                        (',readonly' if m['readonly'] else '')]
        for key, value in sorted(p['environment'].items()):
            command += ['--env', key + '=' + value]
        command += ['--entrypoint', 'python3', IMAGE, *p['args']]
        save(ROOT / '0010-composite-collection-launch-once.json', dict(plan=p, admission=admission, automatic_retry=False))
        try:
            DESTINATION.mkdir(exist_ok=False)
            (DESTINATION / 'tmp').mkdir(exist_ok=False)
            result = subprocess.run(command, capture_output=True, text=True)
            save(ROOT / '0010-composite-collection-docker-create.json', dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
            assert result.returncode == 0, result.stderr
            cid = result.stdout.strip()
            d = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
            assert d['Id'] == cid and d['Image'] == IMAGE and d['Args'] == p['args']
            save(ROOT / '0010-composite-collection-actual-launch.json', dict(container_id=cid, state=d['State']))
            print(json.dumps(dict(container_id=cid, state=d['State'])))
        except BaseException as exc:
            save(ROOT / '0010-composite-collection-launch-failure.json', dict(error_type=type(exc).__name__, error=str(exc), automatic_retry=False))
            raise
        return
    launch = json.loads((ROOT / '0010-composite-collection-actual-launch.json').read_bytes())
    cid = launch['container_id']
    d = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
    assert d['Id'] == cid and d['State']['Status'] == 'exited', 'Wait for the existing collector, never relaunch'
    logs = subprocess.run(['docker', 'logs', cid], capture_output=True)
    for name, data in [('stdout', logs.stdout), ('stderr', logs.stderr)]:
        with (ROOT / ('0010-composite-collection-' + name + '.log')).open('xb') as stream:
            stream.write(data)
    save(ROOT / '0010-composite-collection-terminal.json', dict(container_id=cid, state=d['State'], logs_returncode=logs.returncode))
    assert d['State']['ExitCode'] == 0 and not d['State']['OOMKilled'], logs.stderr.decode(errors='replace')
    receipt = DESTINATION / 'collection-once/0010-composite-source-target-factor-readback.json'
    proof = json.loads(receipt.read_bytes())
    assert proof['original_numeric_exit_code'] == 1 and proof['factor_repair_exit_code'] == 0
    assert proof['actual_local_collection_exit_code'] == 0 and proof['original_six_numeric_oracles_passed'] is True
    assert proof['events'] == 124 and proof['teacher_model_improvement_labels'] == 148075 and proof['factor_rows'] == 2003
    print(json.dumps(dict(collection_complete=True, receipt=str(receipt), receipt_SHA256=sha(receipt),
                          original_failed_attempt_preserved=True, index_advanced=False)))


if __name__ == '__main__':
    main()
