from guarded_input_stream_candidate import send_stream
"""Candidate only: gate stdin on a pinned independent guard; wait on container PID.

No deployment or retry authorization is supplied by this module. Callers must
admit their frozen command, source, input and resource contract separately.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

import exact_container_wall_guard as guard


def inspect_candidate(name):
    result = subprocess.run(['docker', 'inspect', name], capture_output=True,
                            text=True, timeout=15)
    if result.returncode:
        if result.stdout.strip() == '[]' and 'no such object:' in result.stderr.lower():
            return None
        raise RuntimeError('Docker inspection failed; no action on unknown state')
    values = json.loads(result.stdout)
    assert len(values) == 1
    return values[0]


def wait_for_container(fd, deadline, *, wait=select.select, now=time.time):
    # Docker client completion is deliberately not an input to this decision.
    while True:
        remaining = max(0, deadline - now())
        ready, _, _ = wait([fd], [], [], remaining)
        if ready:
            return 'container_exited'
        if now() >= deadline:
            return 'deadline_reached'


def send_request(fd, request, deadline):
    raw = json.dumps(request, allow_nan=False).encode() + b'\n'
    if len(raw) > 1024**2:
        raise ValueError('stdin request exceeds candidate bound')
    os.set_blocking(fd, False)
    offset = 0
    while offset < len(raw):
        remaining = min(10, deadline - time.time())
        if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
            raise TimeoutError('guarded stdin delivery deadline')
        try:
            offset += os.write(fd, raw[offset:])
        except BlockingIOError:
            continue


def supervise(*, root, command, policy_template, request, guard_path,
              expected_guard_sha256, payload_source_fd=None, payload_bytes=0):
    if not __debug__:
        raise RuntimeError('identity gates require normal Python')
    root = Path(root).resolve(strict=True)
    guard_path = Path(guard_path).resolve(strict=True)
    assert hashlib.sha256(guard_path.read_bytes()).hexdigest() == expected_guard_sha256
    assert command[:2] == ['docker', 'run'] and '--interactive' in command
    assert '--detach' not in command
    assert '--rm' not in command, 'retain candidate container and failure evidence'
    assert policy_template['job_root'] == str(root)
    name = policy_template['container_name']
    assert command[command.index('--name') + 1] == name
    assert inspect_candidate(name) is None, 'never attach or replace existing work'
    contract = root / policy_template['contract_name']
    contract_raw = contract.read_bytes()
    assert hashlib.sha256(contract_raw).hexdigest() == policy_template['contract_sha256']
    resources = json.loads(contract_raw)[policy_template['resource_key']]
    assert resources['CPU_affinity'] == [policy_template['CPU']]
    assert resources['RAM_bytes'] == 2*1024**3 and resources['swap_bytes'] == 0
    assert resources['wall_seconds'] == policy_template['wall_seconds']
    assert type(resources['wall_seconds']) is int and 0 < resources['wall_seconds'] <= 14400
    output = root / 'supervision'
    output.mkdir()  # unique invocation, never overwrite previous evidence
    cid_path = output/'owned-container-id'
    assert '--cidfile' not in command
    command = command[:2] + ['--cidfile', str(cid_path)] + command[2:]
    policy = None
    fd = None
    client = None
    protector = None
    started_input = False
    result = {'scientific_acceptance': False, 'request_started': False}
    try:
        with (output/'container.log').open('x') as log:
            client = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        startup_deadline = time.monotonic() + 20
        info = None
        while time.monotonic() < startup_deadline:
            info = inspect_candidate(name)
            if info is not None and cid_path.exists():
                break
            if client.poll() is not None:
                raise RuntimeError('Docker client exited before container identity')
            time.sleep(.05)
        if info is None or not info['State']['Running']:
            raise RuntimeError('container did not reach guarded input gate')
        assert cid_path.read_text().strip() == info['Id'], 'only the container created by this client'
        policy = dict(policy_template, container_id=info['Id'],
                      container_PID=info['State']['Pid'], started_at=info['State']['StartedAt'])
        guard.verify_identity(info, policy)
        assert info['HostConfig']['ReadonlyRootfs'] is True
        assert info['HostConfig']['PidsLimit'] == 64
        assert info['HostConfig']['NetworkMode'] == policy_template['network']
        assert info['HostConfig']['Privileged'] is False
        assert not info['HostConfig'].get('DeviceRequests')
        assert 'CUDA_VISIBLE_DEVICES=' in info['Config']['Env']
        assert 'NVIDIA_VISIBLE_DEVICES=void' in info['Config']['Env']
        deadline = datetime.fromisoformat(policy['started_at'].replace('Z', '+00:00')).timestamp() + policy['wall_seconds']
        fd = os.pidfd_open(policy['container_PID'])
        policy_path = output/'policy.json'
        guard.write_once(policy_path, policy)
        guard_output = output/'guard'
        guard_output.mkdir()
        with (output/'guard.log').open('x') as log:
            protector = subprocess.Popen(['python3', '-I', '-u', str(guard_path),
                '--policy', str(policy_path), '--output', str(guard_output)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        admission_deadline = min(deadline, time.time() + 20)
        watch_path = guard_output/'watch-start.json'
        watch = None
        while watch is None:
            if protector.poll() is not None or time.time() >= admission_deadline:
                raise RuntimeError('independent guard did not reach input admission')
            if watch_path.exists():
                try:
                    watch = json.loads(watch_path.read_bytes())
                except json.JSONDecodeError:
                    pass  # write_once may still be flushing this small new file
            if watch is not None:
                break
            time.sleep(.05)
        assert watch['policy_sha256'] == hashlib.sha256(policy_path.read_bytes()).hexdigest()
        assert watch['original_process_PID'] == policy['container_PID']
        assert watch['guard_PID'] == protector.pid
        assert watch['deadline_unix'] == deadline
        assert protector.poll() is None
        guard.verify_identity(guard.inspect(policy['container_id']), policy)
        guard.write_once(output/'input-admission.json', {
            'container_id': policy['container_id'], 'client_PID': client.pid,
            'guard_PID': protector.pid, 'deadline_unix': deadline,
            'guard_ready_before_request': True, 'scientific_acceptance': False})
        started_input = True
        send_request(client.stdin.fileno(), request, deadline)
        if payload_source_fd is not None:
            send_stream(payload_source_fd, client.stdin.fileno(), payload_bytes, deadline)
        client.stdin.close()
        outcome = wait_for_container(fd, deadline)
        if outcome == 'deadline_reached':
            final = guard.inspect(policy['container_id'])
            if final is not None:
                guard.enforce_expired(final, policy, expired=True, stop=guard.stop)
        after = guard.inspect(policy['container_id'])
        assert after is not None and after['State']['Running'] is False
        # Natural container exit is not experiment acceptance; inspect job receipt separately.
        result.update(status='container_terminal', outcome=outcome,
                      container_id=policy['container_id'], final_state=after['State'])
    except BaseException as exc:
        result.update(status='supervision_failed', error_type=type(exc).__name__)
        if cid_path.exists() and not started_input:
            # Only this newly created, identity-pinned, not-yet-fed candidate.
            owned = cid_path.read_text().strip()
            assert len(owned) == 64 and all(x in '0123456789abcdef' for x in owned)
            info = guard.inspect(owned)
            if info is not None:
                assert info['Id'] == owned and info['Name'] == '/' + name
                assert info['Image'] == policy_template['image']
                if info['State']['Running']:
                    guard.stop(owned)
            result['unfed_candidate_stopped'] = True
        # After input delivery the independent original-budget guard stays alive.
        raise
    finally:
        if fd is not None:
            os.close(fd)
        if client is not None and client.stdin is not None and not client.stdin.closed:
            client.stdin.close()
        result.update(request_started=started_input,
                      guard_PID=protector.pid if protector else None,
                      checked_at=datetime.now(timezone.utc).isoformat())
        guard.write_once(output/'supervisor-terminal.json', result)
    return result
