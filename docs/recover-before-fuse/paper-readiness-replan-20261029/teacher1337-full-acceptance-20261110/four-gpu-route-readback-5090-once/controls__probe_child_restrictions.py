"""Small synthetic Linux isolation probe; no teacher data or numerical oracle."""
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing
import os
import socket
import subprocess
import sys
import traceback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def denied(callback):
    try:
        value = callback()
    except PermissionError as exc:
        return dict(denied=True, errno=exc.errno)
    if hasattr(value, 'close'):
        value.close()
    raise AssertionError('Forbidden operation unexpectedly succeeded')


def worker(value):
    proof = denied(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    return dict(value=value + 1, pid=os.getpid(), internet_socket=proof,
                uid=os.getuid())


def child(root):
    input_path = root / 'inputs/root-owned.txt'
    permissive = root / 'inputs/permissive.txt'
    output = root / 'output'
    assert os.getuid() == os.geteuid() == 65534
    assert input_path.read_text() == 'unchanged input\n'
    checks = {}
    checks['write_root_owned_input'] = denied(lambda: input_path.open('a'))
    checks['write_world_writable_input'] = denied(lambda: permissive.open('a'))
    checks['truncate_input'] = denied(lambda: os.truncate(permissive, 0))
    checks['rename_input'] = denied(lambda: permissive.rename(root / 'inputs/renamed.txt'))
    checks['delete_input'] = denied(lambda: permissive.unlink())
    checks['create_in_input_directory'] = denied(lambda: (root / 'inputs/new.txt').touch())
    checks['chmod_input'] = denied(lambda: input_path.chmod(0o666))
    checks['chown_input'] = denied(lambda: os.chown(input_path, 65534, 65534))
    checks['write_outside_output'] = denied(lambda: Path('/tmp/forbidden-child-probe.txt').touch())
    for family, name in ((socket.AF_INET, 'IPv4'), (socket.AF_INET6, 'IPv6')):
        for kind, label in ((socket.SOCK_STREAM, 'stream'), (socket.SOCK_DGRAM, 'datagram')):
            checks[name + '_' + label] = denied(lambda f=family, k=kind: socket.socket(f, k))
    checks['netlink'] = denied(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0))
    left, right = socket.socketpair()
    try:
        left.sendall(b'fixture')
        assert right.recv(7) == b'fixture'
    finally:
        left.close()
        right.close()
    (output / 'ordinary-write.txt').write_text('allowed output\n')
    with multiprocessing.get_context('fork').Pool(2) as pool:
        workers = pool.map(worker, [10, 20])
    assert [r['value'] for r in workers] == [11, 21]
    assert all(r['uid'] == 65534 and r['internet_socket']['denied'] for r in workers)
    (output / 'renamed-write.txt').write_text('temporary\n')
    (output / 'renamed-write.txt').rename(output / 'final-write.txt')
    (output / 'final-write.txt').unlink()
    result = dict(checks=checks, input_readable=True, output_write_allowed=True,
                  UNIX_socketpair_allowed=True, fork_pool=workers,
                  numerical_oracle_called=False, synthetic_fixtures_only=True)
    write(output / 'synthetic-child-result.json', result)
    print(json.dumps(result), flush=True)


def parent(root, helper):
    assert sys.platform == 'linux' and os.geteuid() == 0
    root.mkdir(exist_ok=False)
    root.chmod(0o755)
    inputs = root / 'inputs'
    inputs.mkdir(mode=0o777)
    inputs.chmod(0o777)  # Prove Landlock, independently of ordinary mode bits.
    original = inputs / 'root-owned.txt'
    original.write_text('unchanged input\n')
    original.chmod(0o444)
    permissive = inputs / 'permissive.txt'
    permissive.write_text('world writable fixture\n')
    permissive.chmod(0o666)
    output = root / 'output'
    output.mkdir(mode=0o755)
    os.chown(output, 65534, 65534)
    pins = {str(p): sha(p) for p in (original, permissive)}
    for family in (socket.AF_INET, socket.AF_INET6):
        s = socket.socket(family, socket.SOCK_STREAM)
        s.close()
    env = dict(os.environ, TMPDIR=str(output), PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, str(helper), '--writable', str(output),
               '--writable', '/dev/shm', '--', sys.executable,
               str(Path(__file__).resolve()), 'child', '--root', str(root)]
    p = subprocess.run(command, capture_output=True, close_fds=True, env=env)
    (root / 'child.stdout.log').write_bytes(p.stdout)
    (root / 'child.stderr.log').write_bytes(p.stderr)
    result = dict(actual_child_returncode=p.returncode, command=command,
                  helper_SHA256=sha(helper), probe_SHA256=sha(__file__),
                  input_SHA_before=pins, input_SHA_after={str(f): sha(f) for f in (original, permissive)},
                  baseline_IPv4_IPv6_socket_creation_passed=True,
                  synthetic_fixtures_only=True, no_teacher_data_opened=True,
                  no_extra_container_privileges=True, numerical_oracle_called=False,
                  actual_teacher_namespace_qualified=False, real_sequence_admitted=False)
    write(root / 'probe-result.json', result)
    assert p.returncode == 0, p.stderr.decode(errors='replace')
    assert result['input_SHA_before'] == result['input_SHA_after']
    assert (output / 'synthetic-child-result.json').is_file()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['parent', 'child'])
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--helper', type=Path, default=Path(__file__).with_name('restrict_numerical_child.py'))
    args = ap.parse_args()
    if args.mode == 'child':
        child(args.root)
    else:
        parent(args.root, args.helper)
