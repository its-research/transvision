"""One bounded transfer batch; retain the failed original and reuse verified bytes."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
import uuid

HERE = Path(__file__).resolve().parent if '__file__' in globals() else None
SOURCE = Path('/Volumes/Data/test/recover-before-fuse')
BASE = Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015')
OLD = Path('/home/lbin/rbf-teacher-seed1337-inputs-20261015.partial')
PIN = '5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de'
BATCH_BYTES = 128 * 1024**2


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def safe_target(root, name):
    rel = Path(name)
    if rel.is_absolute() or '..' in rel.parts or '\\' in name or not rel.parts:
        raise ValueError('unsafe member name')
    if rel.parts[0] not in ('artifacts', 'receipts'):
        raise ValueError('unexpected input namespace')
    p = root
    if p.is_symlink():
        raise ValueError('symlink root')
    for part in rel.parts:
        p = p / part
        if p.is_symlink():
            raise ValueError('symlink in input path')
    return p


def verified(path, entry):
    return (path.is_file() and not path.is_symlink() and
            path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'])


def select_batch(entries, seen, cap=BATCH_BYTES):
    result = []
    size = 0
    for name, entry in entries.items():
        if name in seen:
            continue
        if entry['bytes'] > cap:
            raise ValueError('member exceeds batch bound')
        if size + entry['bytes'] > cap:
            break
        result.append(name)
        size += entry['bytes']
    return result


def allocated_bytes(trees):
    inodes = {}
    for tree in trees:
        for path in tree.rglob('*'):
            if path.is_file() and not path.is_symlink():
                st = path.stat()
                inodes[(st.st_dev, st.st_ino)] = st.st_blocks * 512
    return sum(inodes.values())


def receive():
    import fcntl
    import resource
    import shutil
    import signal

    os.sched_setaffinity(0, {1})
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['NVIDIA_VISIBLE_DEVICES'] = 'void'
    started = time.time()
    def timeout(*_):
        raise TimeoutError('batch wall limit 600 seconds reached')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600)
    raw = sys.stdin.buffer.readline(16 * 1024**2)
    assert hashlib.sha256(raw).hexdigest() == PIN
    manifest = json.loads(raw)
    entries = {x['name']: x for x in manifest['files']}
    assert len(entries) == len(manifest['files']) == 32692
    assert sum(x['bytes'] for x in entries.values()) == manifest['total_bytes'] == 3289972388
    assert not BASE.exists() and not BASE.is_symlink()
    root = BASE.with_name(BASE.name + '.partial')
    assert not root.is_symlink() and not OLD.is_symlink()
    assert not Path('/proc/924354').exists(), 'original receiver still present'
    mem = {s.split(':')[0]: int(s.split()[1]) * 1024
           for s in Path('/proc/meminfo').read_text().splitlines()}
    assert mem['MemAvailable'] > 4 * 1024**3
    reserve = 8 * 1024**3
    collector = Path('/home/lbin/rbf-teacher-rank6-compact-20261015')
    used = sum(p.stat().st_blocks * 512 for p in collector.rglob('*') if p.is_file())
    inputs_used = allocated_bytes((OLD, root))
    assert inputs_used < 4 * 1024**3
    # Already allocated input bytes are included in df's used bytes. Reserve
    # only their remaining allowance, retaining the same aggregate 4 GiB cap.
    assert shutil.disk_usage(root.parent).free > (max(0, 48 * 1024**3 - used) +
            (4 * 1024**3 - inputs_used) + reserve), 'combined remaining storage reserve unavailable'
    root.mkdir(exist_ok=True)
    lock = (root / 'receiver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempt = str(uuid.uuid4())
    record_path = root / ('batch-' + attempt + '.json')
    seen = set()
    reused = 0
    received_bytes = 0
    result = {'attempt': attempt, 'pid': os.getpid(), 'status': 'running',
              'manifest_sha256': PIN, 'wall_limit_seconds': 600,
              'CPU_affinity': [1], 'address_space_bytes': 2 * 1024**3,
              'CUDA_VISIBLE_DEVICES': '', 'max_batch_bytes': BATCH_BYTES,
              'max_input_bytes': 4 * 1024**3, 'free_reserve_bytes': reserve,
              'original_partial_preserved': str(OLD), 'scientific_acceptance': False}
    def save():
        result.update(verified_files=len(seen), received_bytes=received_bytes,
                      reused_files=reused, observed_at=time.time())
        record_path.write_text(json.dumps(result, indent=2))
    save()
    try:
        for name, entry in entries.items():
            target = safe_target(root, name)
            if target.exists():
                assert verified(target, entry), 'existing candidate input changed'
                seen.add(name)
                continue
            old = safe_target(OLD, name)
            if verified(old, entry):
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(old, target)
                seen.add(name)
                reused += 1
        names = select_batch(entries, seen)
        # Count failed partials too; hardlinks consume only one physical copy.
        assert allocated_bytes((OLD, root)) + BATCH_BYTES + 16 * 1024**2 < 4 * 1024**3
        save()
        print(json.dumps({'stage': 'batch_plan', 'attempt': attempt, 'names': names,
                          'verified_files': len(seen), 'reused_files': reused,
                          'batch_bytes': sum(entries[n]['bytes'] for n in names)}), flush=True)
        expected = set(names)
        received = set()
        with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as archive:
            for member in archive:
                assert member.isfile() and not member.issparse()
                assert member.name in expected and member.name not in received
                entry = entries[member.name]
                assert member.size == entry['bytes']
                target = safe_target(root, member.name)
                assert not target.exists()
                target.parent.mkdir(parents=True, exist_ok=True)
                pending = target.with_name(target.name + '.incoming-' + attempt)
                h = hashlib.sha256()
                n = 0
                with archive.extractfile(member) as src, pending.open('xb') as dst:
                    for block in iter(lambda: src.read(1024**2), b''):
                        n += len(block)
                        received_bytes += len(block)
                        assert n <= entry['bytes'] and received_bytes <= BATCH_BYTES
                        assert shutil.disk_usage(root).free > reserve + len(block)
                        dst.write(block)
                        h.update(block)
                assert n == entry['bytes'] and h.hexdigest() == entry['sha256']
                assert verified(pending, entry), 'stored bytes differ'
                pending.rename(target)
                received.add(member.name)
                seen.add(member.name)
                if len(received) % 100 == 0:
                    save()
        assert received == expected
        result['status'] = 'batch_completed'
        result['full_input_transfer_verified'] = seen == set(entries)
        result['wall_seconds'] = time.time() - started
        save()
        if result['full_input_transfer_verified']:
            # Every existing file was freshly hashed in this invocation; newly
            # received files were independently reopened and hashed above.
            (root / 'input-manifest.json').write_bytes(raw)
            result['status'] = 'completed'
            (root / 'transfer-result.json').write_text(json.dumps(result, indent=2))
            root.rename(BASE)
        print(json.dumps(result), flush=True)
    except BaseException as e:
        result.update(status='failed', error_type=type(e).__name__, error=str(e))
        save()
        print(json.dumps(result), flush=True)
        raise


def send():
    raw = (HERE / 'seed1337-container-input-manifest.json').read_bytes() + b'\n'
    assert hashlib.sha256(raw).hexdigest() == PIN
    entries = {x['name']: x for x in json.loads(raw)['files']}
    source = Path(__file__).read_text()
    p = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                          'lbin@10.100.35.112',
                          'python3 -u -c ' + shlex.quote(source) + ' --receive'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    record = {'launcher_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'manifest_sha256': PIN, 'scientific_acceptance': False}
    output = HERE / ('input-batch-' + str(uuid.uuid4()) + '.json')
    try:
        p.stdin.write(raw)
        p.stdin.flush()
        line = p.stdout.readline()
        plan = json.loads(line)
        assert plan['stage'] == 'batch_plan'
        names = plan['names']
        assert len(names) == len(set(names)) and all(n in entries for n in names)
        assert sum(entries[n]['bytes'] for n in names) <= BATCH_BYTES
        record['plan'] = {k: v for k, v in plan.items() if k != 'names'}
        record['plan']['files'] = len(names)
        print(json.dumps(record['plan']), flush=True)
        with tarfile.open(fileobj=p.stdin, mode='w|') as archive:
            for name in names:
                path = safe_target(SOURCE, name)
                assert verified(path, entries[name]), 'local source bytes changed'
                info = tarfile.TarInfo(name)
                info.size = entries[name]['bytes']
                info.mode = 0o644
                with path.open('rb') as src:
                    archive.addfile(info, src)
        p.stdin.close()
        p.stdin = None
    except BaseException as e:
        record.update(client_error_type=type(e).__name__, client_error=str(e))
        if p.stdin:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            p.stdin = None
    stdout, stderr = p.communicate(timeout=60)
    record.update(returncode=p.returncode, stdout=stdout.decode(), stderr=stderr.decode())
    with output.open('x') as dst:
        json.dump(record, dst, indent=2)
    print(json.dumps(record), flush=True)
    if p.returncode or 'client_error' in record:
        raise SystemExit(1)


if __name__ == '__main__':
    if sys.argv[1:] == ['--receive']:
        receive()
    elif not sys.argv[1:]:
        send()
    else:
        raise SystemExit('unexpected arguments')
