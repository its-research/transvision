"""Collect the existing successful 0094 attempt, after actual source closure.

All work in this file is Linux-side. No numerical oracle is executed.
"""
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
PREP = Path('/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106')
NUMERIC = Path('/home/lbin/rbf0094-validated-cache8-once-20261109')
FROZEN = Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace')
CID = '83e0342296fe30d6adb1977d48bb4b2a51fa4d0269a6271c6d79833665fb4c66'
COLLECTOR_SHA = 'fee648f4cc118446d26bcd1e776fdd6cfa23756c617c796a0a8672e6b1165fe1'
PLAN_SOURCE_SHA = 'ff4f392c2f0462321f029740758bfbc4838d3ef9a9f1064d49d1a6a324e13a9b'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def ordinary(path):
    path = Path(path).absolute()
    assert path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), str(path)
    return path


def plan():
    source = PREP / '0094-collection-final-launch-plan-prepared-20261109.json'
    assert sha(source) == PLAN_SOURCE_SHA
    previous = json.loads(source.read_bytes())
    assert previous['read_only_root'] is True and previous['user'] == '1000:1000'
    mounts = []
    for mount in previous['mounts']:
        if mount['source'].endswith('/source7-approved-once'):
            continue
        copied = dict(mount)
        if copied['source'] == '/var/run/docker.sock':
            alias = Path('/var/run/docker.sock').stat()
            canonical = Path('/run/docker.sock').stat()
            assert Path('/var/run').is_symlink() and os.readlink('/var/run') == '/run'
            assert (alias.st_dev, alias.st_ino) == (canonical.st_dev, canonical.st_ino)
            copied['source'] = '/run/docker.sock'
        if copied['source'] == str(PREP):
            copied['readonly'] = True
        mounts.append(copied)
    mounts += [dict(source=str(ROOT), destination=str(ROOT), readonly=True),
               dict(source=str(CURRENT), destination=str(CURRENT), readonly=False),
               dict(source=str(CURRENT / 'source7-once'), destination=str(CURRENT / 'source7-once'), readonly=True),
               dict(source=str(NUMERIC), destination=str(NUMERIC), readonly=True),
               dict(source=str(FROZEN), destination=str(FROZEN), readonly=True)]
    tmp = CURRENT / 'collection-tmp-cache8-once'
    return dict(at=now(), image=previous['image'], user=previous['user'],
                read_only_root=True, group_add=previous['group_add'], network_mode=previous['network_mode'],
                mounts=mounts, container_name='rbf0094-cache8-final-collection-20261110',
                args=[str(ROOT / 'collect_cache8_mapped.py'), '--output', str(CURRENT / 'final-collection-on112-once'),
                      '--original7-proof', str(CURRENT / 'source7-once/complete-source-seven.json'),
                      '--expected-numeric-container-id', CID],
                environment=dict(previous['environment'], TMPDIR=str(tmp)), TMPDIR=str(tmp),
                original_plan_SHA256=PLAN_SOURCE_SHA, collector_SHA256=COLLECTOR_SHA,
                successful_numeric_container_id=CID, numerical_reexecution=False,
                existing_tasks_mutated=False, automatic_retry=False)


def admitted(p):
    assert sha(ordinary(ROOT / 'collect_cache8_mapped.py')) == COLLECTOR_SHA
    source = ordinary(CURRENT / 'source7-once/complete-source-seven.json')
    s = json.loads(source.read_bytes())
    assert s['all7_full_source_SHA_passed_on112'] is True and s['exact_EOF'] is True
    assert s['sequence'] == '0094' and s['successful_numeric_container_id'] == CID
    assert s['remote_payload_saved'] is False and s['Mac_computation'] is False
    original = ordinary(PREP / 'source_preparation.json')
    assert sha(original) == s['source_preparation_SHA'] == '6e15c3d63328f11fe60e92c6d90e1befb5b3c05f998d6b877e3f6e8d852802e2'
    rows = json.loads(original.read_bytes())['original_files']
    assert [{k: r[k] for k in ('path', 'bytes', 'sha256')} for r in rows] == s['files']
    client = ordinary(ROOT / 'source-client-closure.json')
    c = json.loads(client.read_bytes())
    assert type(c['actual_client_exit_code']) is int and c['actual_client_exit_code'] == 0
    assert c['original_client_session_id'] == 23985
    assert c['source_before_metadata'] == c['source_after_metadata'] and c['source_metadata_stable'] is True
    assert c['source7_proof_SHA256'] == sha(source) and c['Mac_SHA_or_numeric_computation'] is False
    assert len(c['source_before_metadata']) == len(rows) == 7
    for meta, row in zip(c['source_before_metadata'], rows):
        assert meta['name'] == Path(row['path']).name and meta['bytes'] == row['bytes']
    raw = ordinary(c['raw_observation_path'])
    assert sha(raw) == c['raw_observation_SHA256']
    d = json.loads(subprocess.check_output(['docker', 'inspect', CID]))[0]
    assert d['Id'] == CID and d['Image'] == p['image']
    assert d['State']['Status'] == 'exited' and d['State']['ExitCode'] == 0 and not d['State']['OOMKilled']
    for m in p['mounts']:
        ordinary(m['source'])
    assert not (CURRENT / 'final-collection-on112-once').exists()
    assert p['container_name'] not in subprocess.check_output(['docker', 'ps', '-a', '--format', '{{.Names}}'], text=True).splitlines()
    v = os.statvfs(CURRENT)
    free = v.f_bavail * v.f_frsize
    mem = {a: int(b.split()[0]) * 1024 for a, b in (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())}
    assert free > 8 * 1024**3 + 32 * 1024**2 and mem['MemAvailable'] > 8 * 1024**3
    return dict(at=now(), source7_SHA256=sha(source), client_SHA256=sha(client),
                free_bytes=free, MemAvailable=mem['MemAvailable'], actual_client_exit_code=0,
                source_metadata_stable=True, original_numeric_exit_code=0)


def command(p):
    result = ['docker', 'run', '--detach', '--restart=no', '--pull=never', '--read-only',
              '--user', p['user'], '--name', p['container_name'], '--network', p['network_mode']]
    for group in p['group_add']:
        result += ['--group-add', group]
    for m in p['mounts']:
        assert ',' not in m['source'] and ',' not in m['destination']
        result += ['--mount', 'type=bind,source=' + m['source'] + ',target=' + m['destination'] + (',readonly' if m['readonly'] else '')]
    for k, v in sorted(p['environment'].items()):
        result += ['--env', k + '=' + v]
    return result + ['--entrypoint', 'python3', p['image'], *p['args']]


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'preflight', 'launch', 'finish'])
    args = parser.parse_args()
    p = plan()
    if args.mode == 'prepare':
        assert sha(ROOT / 'collect_cache8_mapped.py') == COLLECTOR_SHA
        save(ROOT / '0094-collection-launch-plan.json', p)
        print(json.dumps(dict(prepared=True, numeric_execution=False, source_closure_required=True)))
        return
    if args.mode in ('preflight', 'launch'):
        admission = admitted(p)
        if args.mode == 'preflight':
            print(json.dumps(admission))
            return
        claim = ROOT / '0094-collection-launch-once.json'
        save(claim, dict(at=now(), plan=p, admission=admission, automatic_retry=False))
        try:
            Path(p['TMPDIR']).mkdir(exist_ok=False)
            result = subprocess.run(command(p), capture_output=True, text=True)
            save(ROOT / '0094-collection-docker-create.json', dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
            assert result.returncode == 0, result.stderr
            cid = result.stdout.strip()
            assert len(cid) == 64 and all(c in '0123456789abcdef' for c in cid)
            d = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
            assert d['Id'] == cid and d['Image'] == p['image'] and d['Args'] == p['args']
            save(ROOT / '0094-collection-actual-launch.json', dict(at=now(), container_id=cid, state=d['State'], image=d['Image']))
            print(json.dumps(dict(container_id=cid, state=d['State'])))
        except BaseException as exc:
            save(ROOT / '0094-collection-launch-failure.json', dict(at=now(), error_type=type(exc).__name__, error=str(exc), automatic_retry=False))
            raise
        return
    launch = json.loads((ROOT / '0094-collection-actual-launch.json').read_bytes())
    cid = launch['container_id']
    d = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
    assert d['Id'] == cid and d['State']['Status'] == 'exited', 'Wait for the existing container; never relaunch'
    logs = subprocess.run(['docker', 'logs', cid], capture_output=True)
    for name, raw in [('stdout', logs.stdout), ('stderr', logs.stderr)]:
        with (ROOT / ('0094-collection-' + name + '.log')).open('xb') as stream:
            stream.write(raw)
    save(ROOT / '0094-collection-terminal.json', dict(at=now(), container_id=cid, state=d['State'], logs_returncode=logs.returncode, automatic_retry=False))
    assert d['State']['ExitCode'] == 0 and not d['State']['OOMKilled'], logs.stderr.decode(errors='replace')
    receipt = CURRENT / 'final-collection-on112-once/first0094-complete-source-target-factor-readback.json'
    proof = json.loads(receipt.read_bytes())
    assert proof['original_six_numeric_oracles_passed'] is True and proof['factor_rows'] == 11314
    assert proof['actual_local_collection_exit_code'] == 0 and proof['source_stream_proof_SHA'] == sha(CURRENT / 'source7-once/complete-source-seven.json')
    print(json.dumps(dict(collection_complete=True, receipt=str(receipt), sha256=sha(receipt), labels=proof['teacher_model_improvement_labels'], index_updated=False)))


if __name__ == '__main__':
    main()
