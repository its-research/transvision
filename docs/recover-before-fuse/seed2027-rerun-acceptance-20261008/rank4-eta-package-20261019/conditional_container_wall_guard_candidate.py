"""Candidate: extend an owned attempt only while its pinned ETA evidence qualifies."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eta_guard_observation_candidate import GuardObserver


def verify_identity(info, policy):
    if not __debug__:
        raise RuntimeError('budget identity checks require assertions')
    assert info['Id'] == policy['container_id']
    assert info['Name'] == '/' + policy['container_name']
    assert info['Image'] == policy['image']
    assert info['State']['StartedAt'] == policy['started_at']
    assert info['HostConfig']['CpusetCpus'] == str(policy['CPU'])
    assert info['HostConfig']['NanoCpus'] == 1000000000
    assert info['HostConfig']['Memory'] == info['HostConfig']['MemorySwap'] == 2*1024**3
    mounts = {item['Destination']: item for item in info['Mounts']}
    assert mounts['/job']['Source'] == policy['job_root'] and mounts['/job']['RW'] is False
    assert mounts['/output']['Source'] == policy['job_root'] + '/output'
    assert mounts['/output']['RW'] is True
    if info['State']['Running']:
        assert info['State']['Pid'] == policy['container_PID']


def enforce_expired(info, policy, *, expired, stop):
    verify_identity(info, policy)
    if not info['State']['Running']:
        return 'already_stopped'
    if expired is not True:
        return 'budget_not_expired'
    stop(policy['container_id'])
    return 'stopped_at_original_wall'


def inspect(container):
    result = subprocess.run(['docker', 'inspect', container], capture_output=True,
                            text=True, timeout=15)
    if result.returncode:
        if 'No such' in result.stderr:
            return None
        raise RuntimeError('Docker inspection failed; no stop attempted')
    values = json.loads(result.stdout)
    assert len(values) == 1
    return values[0]


def stop(container):
    subprocess.run(['docker', 'stop', '--time', '0', container], capture_output=True,
                   text=True, timeout=15, check=True)


def write_once(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def run(policy_path, output):
    assert not policy_path.is_symlink() and policy_path.stat().st_size < 16384
    raw = policy_path.read_bytes()
    policy = json.loads(raw)
    assert policy['kind'] == 'rbf_conditional_ETA_wall_guard_candidate_v1'
    assert type(policy['wall_seconds']) is int and 0 < policy['wall_seconds'] <= 14400
    assert type(policy['CPU']) is int and policy['CPU'] in (0, 1, 2)
    assert len(policy['container_id']) == 64
    contract_path = Path(policy['job_root']) / policy['contract_name']
    assert contract_path.is_file() and not contract_path.is_symlink()
    contract_raw = contract_path.read_bytes()
    assert hashlib.sha256(contract_raw).hexdigest() == policy['contract_sha256']
    resources = json.loads(contract_raw)[policy['resource_key']]
    assert resources['wall_seconds'] == policy['wall_seconds']
    assert resources['CPU_affinity'] == [policy['CPU']]
    assert resources['RAM_bytes'] == 2*1024**3 and resources['swap_bytes'] == 0
    assert output.is_dir() and not output.is_symlink()
    extension = policy['eta_extension']
    assert extension == json.loads(contract_raw)['eta_extension']
    assert extension['authority'] == '112可以超过四小时，只要eta日志齐全'
    assert extension['attempt_id'] == policy['container_name']
    assert type(extension['poll_seconds']) is int and 0 < extension['poll_seconds'] <= 60
    assert type(extension['max_log_bytes']) is int and extension['max_log_bytes'] > 0
    assert extension['max_log_age_seconds'] >= 2*extension['poll_seconds']
    observer = GuardObserver(output/'eta-observations', attempt_id=extension['attempt_id'],
        max_log_bytes=extension['max_log_bytes'], max_log_age_seconds=extension['max_log_age_seconds'],
        allow_unknown_eta=extension.get('allow_unknown_eta',False))
    eta_path = Path(policy['job_root'])/'output'/'eta.jsonl'
    deadline = datetime.fromisoformat(policy['started_at'].replace('Z', '+00:00')).timestamp() + policy['wall_seconds']
    base = {'policy_sha256': hashlib.sha256(raw).hexdigest(),
            'container_id': policy['container_id'], 'wall_seconds': policy['wall_seconds'],
            'deadline_unix': deadline, 'scientific_acceptance': False,
            'experiment_restarted': False, 'output_files_deleted_by_guard': False}
    initial = inspect(policy['container_id'])
    if initial is None:
        action = 'container_already_absent'
    else:
        verify_identity(initial, policy)
        if not initial['State']['Running']:
            action = 'already_stopped'
        else:
            # Bind the original Linux process, not a reusable PID number.
            try:
                fd = os.pidfd_open(policy['container_PID'])
            except ProcessLookupError:
                action = 'original_process_already_exited'
            else:
                try:
                    again = inspect(policy['container_id'])
                    if again is None or not again['State']['Running']:
                        action = 'original_process_already_exited'
                    else:
                        verify_identity(again, policy)
                        remaining = max(0, deadline - time.time())
                        write_once(output/'watch-start.json', dict(base,
                            checked_at=datetime.now(timezone.utc).isoformat(),
                            original_process_PID=policy['container_PID'],
                            wait_seconds=remaining, guard_PID=os.getpid()))
                        while True:
                            ready, _, _ = select.select([fd], [], [], extension['poll_seconds'])
                            if ready:
                                action = 'original_process_exited_without_intervention'
                                break
                            current = inspect(policy['container_id'])
                            if current is None or not current['State']['Running']:
                                action = 'original_process_exited_without_intervention'
                                break
                            verify_identity(current, policy)
                            assessment = observer.observe(eta_path, now=time.time())
                            if time.time() >= deadline and not assessment['extension_evidence_satisfied']:
                                # Reinspect identity immediately before acting on this owned attempt.
                                final = inspect(policy['container_id'])
                                action = ('container_absent_at_deadline' if final is None else
                                          enforce_expired(final, policy, expired=True, stop=stop))
                                break
                finally:
                    os.close(fd)
    after = inspect(policy['container_id'])
    if action == 'stopped_at_original_wall':
        assert after is None or after['State']['Running'] is False
    terminal = dict(base, action=action, checked_at=datetime.now(timezone.utc).isoformat(),
                    final_state=after['State'] if after else None)
    write_once(output/'terminal.json', terminal)
    print(json.dumps(terminal), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.policy, args.output)
