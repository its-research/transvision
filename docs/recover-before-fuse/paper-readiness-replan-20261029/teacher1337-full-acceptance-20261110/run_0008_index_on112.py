"""Join the completed 0008 ClearML receipt once, after the real index25."""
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
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
NAME = 'rbf0008-clearml-index26-20261110'
INDEX = 'original1337-twentysix-targets-twentysix-factors-current-source-join-20261110.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def ordinary(path):
    path = Path(path).absolute()
    assert path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), str(path)
    return path


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preflight', 'launch', 'finish'])
    args = parser.parse_args()
    if args.mode == 'finish':
        launch = json.loads((ROOT / '0008-index26-actual-launch.json').read_bytes())
        cid = launch['container_id']
        actual = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
        assert actual['Id'] == cid and actual['State']['Status'] == 'exited', 'Wait for the existing join; never relaunch'
        logs = subprocess.run(['docker', 'logs', cid], capture_output=True)
        for name, raw in [('stdout', logs.stdout), ('stderr', logs.stderr)]:
            with (ROOT / ('0008-index26-' + name + '.log')).open('xb') as stream:
                stream.write(raw)
        save(ROOT / '0008-index26-terminal.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
             container_id=cid, state=actual['State'], logs_returncode=logs.returncode, automatic_retry=False))
        assert actual['State']['ExitCode'] == 0 and actual['State']['OOMKilled'] is False, logs.stderr.decode(errors='replace')
        file = ROOT / 'index26-output' / INDEX
        value = json.loads(file.read_bytes())
        assert value['full_scoped_qualified_sequences'] == 26 and value['remaining_target_sequences'] == 20
        assert value['full_scoped_qualified_events'] == 3745 and value['factor_qualified_rows'] == 102210
        assert value['full46_accepted'] is False and value['priority_training_admitted'] is False
        print(json.dumps(dict(index=str(file), sha256=sha(file), qualified_sequences=26,
                              external_index_readback_still_required=True)))
        return
    plan_path = ROOT / '0008-index26-mount-plan.json'
    plan = json.loads(plan_path.read_bytes())
    prepared = json.loads((ROOT / '0008-index26-preparation.json').read_bytes())
    assert prepared['mount_plan_SHA256'] == sha(plan_path)
    assert plan['image'] == IMAGE and plan['entry'] == str(ROOT / 'join0008_clearml_index26.py')
    assert plan['entry_SHA256'] == prepared['entry_SHA256'] == sha(ordinary(plan['entry']))
    spec = importlib.util.spec_from_file_location('actual_index26_prerequisites', plan['entry'])
    join = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(join)
    predecessor = join.prior25()
    pins = dict(prior=predecessor['index_SHA256'], **join.collection_closed())
    output = ROOT / 'index26-output'
    assert not output.exists()
    assert NAME not in subprocess.check_output(['docker', 'ps', '-a', '--format', '{{.Names}}'], text=True).splitlines()
    assert [m['source'] for m in plan['mounts'] if not m['readonly']] == [str(output)]
    for mount in plan['mounts']:
        assert type(mount['readonly']) is bool and ',' not in mount['source'] and ',' not in mount['destination']
        if mount['readonly']:
            ordinary(mount['source'])
    v = os.statvfs(ROOT)
    free = v.f_bavail * v.f_frsize
    assert free > 8 * 1024**3 + 32 * 1024**2
    admission = dict(at=datetime.datetime.now().astimezone().isoformat(), proof_SHA256=pins,
                     plan_SHA256=sha(plan_path), entry_SHA256=plan['entry_SHA256'], free_bytes=free,
                     only_new_index_output_writable=True, numerical_execution=False)
    if args.mode == 'preflight':
        print(json.dumps(admission))
        return
    command = ['docker', 'run', '--detach', '--name', NAME, '--restart=no', '--pull=never',
               '--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=1000:1000']
    for mount in plan['mounts']:
        command += ['--mount', 'type=bind,source=' + mount['source'] + ',target=' + mount['destination'] +
                    (',readonly' if mount['readonly'] else '')]
    command += ['--entrypoint', 'python3', IMAGE, plan['entry']]
    for name, pin in pins.items():
        command += ['--' + name + '-SHA256', pin]
    save(ROOT / '0008-index26-launch-once.json', dict(admission=admission, command=command, automatic_retry=False))
    try:
        output.mkdir(exist_ok=False)
        result = subprocess.run(command, capture_output=True, text=True)
        save(ROOT / '0008-index26-docker-create.json', dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        assert result.returncode == 0, result.stderr
        cid = result.stdout.strip()
        assert len(cid) == 64 and all(c in '0123456789abcdef' for c in cid)
        actual = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
        assert actual['Id'] == cid and actual['Image'] == IMAGE
        save(ROOT / '0008-index26-actual-launch.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
             container_id=cid, state=actual['State']))
        print(json.dumps(dict(container_id=cid, state=actual['State'])))
    except BaseException as exc:
        save(ROOT / '0008-index26-launch-failure.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
             error_type=type(exc).__name__, error=str(exc), automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
