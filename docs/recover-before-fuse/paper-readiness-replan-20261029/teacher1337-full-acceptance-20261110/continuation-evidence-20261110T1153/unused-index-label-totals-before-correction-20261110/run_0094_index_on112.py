"""Run the prepared index-24 join once after collection and external readback."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
CURRENT = Path('/home/lbin/rbf0094-cache8-collection-20261110')
ENTRY_SHA = '5640da37cd281b81840d63d312d068199e23e3b7c913badaad7aa8b8192c65d2'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
NAME = 'rbf0094-cache8-index24-20261110'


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


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preflight', 'launch', 'finish'])
    args = parser.parse_args()
    if args.mode == 'finish':
        launch = json.loads((ROOT / '0094-index24-actual-launch.json').read_bytes())
        cid = launch['container_id']
        d = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
        assert d['Id'] == cid and d['State']['Status'] == 'exited', 'Wait for the existing join; never relaunch'
        logs = subprocess.run(['docker', 'logs', cid], capture_output=True)
        for name, raw in [('stdout', logs.stdout), ('stderr', logs.stderr)]:
            with (ROOT / ('0094-index24-' + name + '.log')).open('xb') as stream:
                stream.write(raw)
        save(ROOT / '0094-index24-terminal.json', dict(at=datetime.datetime.now().astimezone().isoformat(), container_id=cid, state=d['State'], automatic_retry=False))
        assert d['State']['ExitCode'] == 0 and not d['State']['OOMKilled'], logs.stderr.decode(errors='replace')
        f = ROOT / 'index24-output/original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261110.json'
        j = json.loads(f.read_bytes())
        assert j['full_scoped_qualified_sequences'] == 24 and j['remaining_target_sequences'] == 22
        assert j['full_scoped_qualified_events'] == 3425 and j['full_scoped_qualified_labels'] == 2588710
        assert j['factor_qualified_rows'] == 89628
        assert j['full46_accepted'] is False and j['priority_training_admitted'] is False
        print(json.dumps(dict(index=str(f), sha256=sha(f), qualified_sequences=24, remaining_sequences=22,
                              events=3425, labels=2588710, factor_rows=89628, external_index_readback_still_required=True)))
        return
    p = json.loads((ROOT / '0094-index24-mount-plan.json').read_bytes())
    assert p['image'] == IMAGE and p['entry'] == str(ROOT / 'join0094_cache8_index24.py')
    assert p['entry_SHA256'] == ENTRY_SHA == sha(ordinary(p['entry']))
    output = ROOT / 'index24-output'
    assert not output.exists()
    assert NAME not in subprocess.check_output(['docker', 'ps', '-a', '--format', '{{.Names}}'], text=True).splitlines()
    assert [m['source'] for m in p['mounts'] if m['readonly'] is False] == [str(output)]
    for m in p['mounts']:
        assert type(m['readonly']) is bool and ',' not in m['source'] and ',' not in m['destination']
        if m['readonly']:
            ordinary(m['source'])
    proof_paths = dict(source7=CURRENT / 'source7-once/complete-source-seven.json',
                       collection=CURRENT / 'final-collection-on112-once/first0094-complete-source-target-factor-readback.json',
                       external=CURRENT / 'external-preservation-once/saved-external-full-SHA-proof.json',
                       client=ROOT / 'source-client-closure.json')
    pins = {name: sha(ordinary(path)) for name, path in proof_paths.items()}
    external = json.loads(proof_paths['external'].read_bytes())
    assert external['external_saved_archive_and_all_members_full_SHA_passed_on112'] is True and external['exact_EOF'] is True
    terminal = json.loads((ROOT / '0094-collection-terminal.json').read_bytes())
    assert terminal['state']['Status'] == 'exited' and terminal['state']['ExitCode'] == 0 and not terminal['state']['OOMKilled']
    v = os.statvfs(ROOT)
    free = v.f_bavail * v.f_frsize
    assert free > 8 * 1024**3 + 32 * 1024**2
    admission = dict(at=datetime.datetime.now().astimezone().isoformat(), proof_SHA256=pins,
                     plan_SHA256=sha(ROOT / '0094-index24-mount-plan.json'), entry_SHA256=ENTRY_SHA,
                     free_bytes=free, only_new_index_output_writable=True, numerical_execution=False)
    if args.mode == 'preflight':
        print(json.dumps(admission))
        return
    command = ['docker', 'run', '--detach', '--name', NAME, '--restart=no', '--pull=never',
               '--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=1000:1000']
    for m in p['mounts']:
        command += ['--mount', 'type=bind,source=' + m['source'] + ',target=' + m['destination'] + (',readonly' if m['readonly'] else '')]
    command += ['--entrypoint', 'python3', IMAGE, p['entry']]
    for name, pin in pins.items():
        command += ['--' + name + '-SHA256', pin]
    save(ROOT / '0094-index24-launch-once.json', dict(admission=admission, command=command, automatic_retry=False))
    try:
        output.mkdir(exist_ok=False)
        result = subprocess.run(command, capture_output=True, text=True)
        save(ROOT / '0094-index24-docker-create.json', dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        assert result.returncode == 0, result.stderr
        cid = result.stdout.strip()
        assert len(cid) == 64 and all(c in '0123456789abcdef' for c in cid)
        d = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
        assert d['Id'] == cid and d['Image'] == IMAGE
        save(ROOT / '0094-index24-actual-launch.json', dict(at=datetime.datetime.now().astimezone().isoformat(), container_id=cid, state=d['State']))
        print(json.dumps(dict(container_id=cid, state=d['State'])))
    except BaseException as exc:
        save(ROOT / '0094-index24-launch-failure.json', dict(at=datetime.datetime.now().astimezone().isoformat(), error_type=type(exc).__name__, error=str(exc), automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
