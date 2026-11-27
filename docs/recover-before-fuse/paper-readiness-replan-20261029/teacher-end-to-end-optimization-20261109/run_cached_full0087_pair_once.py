"""Prepared once-only112 full pair launcher. Requires a fresh explicit grant.

No action on import. All source checks, computation and hashes run on Linux.
Preserves original frozen container flags, all checks and old attempt outputs.
"""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

OLD = Path('/home/lbin/rbf-full0087-optimized-pair-20261109-once')
CONTROL = Path('/home/lbin/rbf-cached-full-driver-preparation-once-20261109')
ROOT = Path('/home/lbin/rbf-full0087-cached-pair-20261109-once')
NAME = ROOT.name
MANIFEST = '067946279cd9100481a47f190de46c27071853248aaa9eb789886028e6ba5727'
OLD_CONTRACT = '63a2a6b20d90daaffacb00818af51debd1462f7c8e9f1338bfb1b00266c94caa'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write('\n')


def command(args):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    require(p.returncode == 0, 'command failed: '+str(args[:3])+' '+p.stderr[-2000:])
    return p.stdout


def verify_sources():
    require(digest(CONTROL/'source-manifest.json') == MANIFEST, 'new control manifest')
    manifest = json.loads((CONTROL/'source-manifest.json').read_bytes())
    for name, pin in manifest['files'].items():
        require(Path(name).name == name, 'ordinary source name')
        p = CONTROL/name
        require(not p.is_symlink() and p.stat().st_size == pin['bytes'] and
                digest(p) == pin['sha256'], 'generated source changed: '+name)


def resource_gate(required):
    active = command(['docker', 'ps', '--format', '{{.ID}} {{.Names}}']).strip()
    require(not active, '112 container busy; preserve existing tasks')
    gpu = command(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader']).strip()
    require(not gpu, '112 GPU occupied')
    mem = {line.split(':')[0]: int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    require(mem['MemAvailable'] >= 8*1024**3, 'available RAM admission')
    free = shutil.disk_usage(ROOT).free
    require(free >= required, 'complete output capacity plus reserve')
    return dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                MemAvailable=mem['MemAvailable'], disk_free=free,
                required_disk=required, active_containers=active, GPU_compute=gpu)


def launch(grant_path):
    require(not ROOT.exists(), 'new once-only output root required')
    external = json.loads(Path(grant_path).read_bytes())
    require(external.get('approved') is True and external.get('scope') == 'cached_full0087_pair_once', 'new explicit scope')
    require(external.get('manifest_SHA256') == MANIFEST, 'approved source identity')
    require(type(external.get('actual_human_reply')) is str and external['actual_human_reply'].strip(), 'actual reply required')
    require(external.get('baseline_count') == external.get('candidate8_count') == 1, 'one pair only')
    verify_sources()
    require(digest(OLD/'control/execution/contract.json') == OLD_CONTRACT, 'original contract')
    ROOT.mkdir()
    save(ROOT/'attempt.json', dict(approved=external, automatic_retry=False))
    try:
        tree = ROOT/'control'
        shutil.copytree(CONTROL, tree)
        # The old manifest covered executable controls, not these separately
        # admitted immutable reference documents. Copy no database payload.
        copied = {}
        for name in ('sources.json', 'plan.json', 'independent-storage.json',
                     'original_factor_reference_binding_fragment.json'):
            source = OLD/'control'/name
            expected = digest(source)
            destination = tree/name
            if destination.exists():
                require(digest(destination) == expected, 'existing reference mismatch')
            else:
                shutil.copyfile(source, destination)
            require(digest(destination) == expected and digest(source) == expected, 'copied reference changed')
            copied[name] = expected
        (tree/'database').mkdir(exist_ok=True)
        for name in ('raw.sqlite', 'compact.sqlite'):
            (tree/'database'/name).touch(exist_ok=False)
        execution = tree/'execution'; execution.mkdir()
        output = ROOT/'output'; output.mkdir()
        tmp = ROOT/'tmp'; tmp.mkdir()
        contract = json.loads((OLD/'control/execution/contract.json').read_bytes())
        capacity = json.loads((OLD/'control/execution/capacity.json').read_bytes())
        require(hashlib.sha256((OLD/'control/execution/capacity.json').read_bytes()).hexdigest()
                == contract['capacity_proof_sha256'], 'original capacity source')
        # Identical complete stream and bounded reports, no added profiling output.
        capacity['attempt_id'] = NAME
        capacity.pop('free_bytes', None)
        capacity.pop('observed_utc', None)
        save(execution/'capacity.json', capacity)
        grant = json.loads((OLD/'control/execution/grant.json').read_bytes())
        grant.update(actual_human_reply=external['actual_human_reply'], attempt_id=NAME,
                     control_source_manifest_sha256=MANIFEST)
        save(execution/'grant.json', grant)
        contract.update(attempt_id=NAME, control_source_manifest_sha256=MANIFEST,
                        grant_sha256=digest(execution/'grant.json'),
                        capacity_proof_sha256=digest(execution/'capacity.json'))
        save(execution/'contract.json', contract)
        required = capacity['two_arm_stream_upper_bound_bytes'] + capacity['remaining_nonstream_output_bounds_by_arm']['baseline'] + 8*1024**3
        save(ROOT/'resource-admission.json', resource_gate(required))
        original = json.loads((OLD/'numeric-launch.json').read_bytes())['command']
        require(IMAGE in original and '--read-only' in original and '--gpus' in original,
                'original frozen execution flags')
        require(original[original.index('--network')+1] == 'none', 'original child network isolation')
        replacements = {str(OLD): str(ROOT), OLD.name: NAME,
                        OLD_CONTRACT: digest(execution/'contract.json')}
        launch_command = []
        for token in original:
            revised = token
            for before, after in replacements.items():
                revised = revised.replace(before, after)
            launch_command.append(revised)
        require(launch_command[launch_command.index('--name')+1] == NAME, 'new container identity')
        require('--cpus' not in launch_command and '--memory' not in launch_command and '--cpuset-cpus' not in launch_command, 'no new resource caps')
        save(ROOT/'launch-request.json', dict(command=launch_command, copied_reference_SHA256=copied,
                                            original_source_tree_preserved=True, automatic_retry=False))
        verify_sources()
        started = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cid = command(launch_command).strip()
        require(len(cid) == 64 and all(c in '0123456789abcdef' for c in cid), 'container identity')
        save(ROOT/'launch.json', dict(container=cid, started_utc=started, contract_SHA256=digest(execution/'contract.json'), automatic_retry=False))
        print(json.dumps(dict(container=cid, root=str(ROOT), started_utc=started)))
    except BaseException as error:
        save(ROOT/'launch-failure.json', dict(type=type(error).__name__, error=str(error), automatic_retry=False))
        raise


if __name__ == '__main__':
    require(sys.platform == 'linux' and __debug__, 'Linux with assertions only')
    p = argparse.ArgumentParser()
    p.add_argument('--grant', required=True)
    launch(p.parse_args().grant)
