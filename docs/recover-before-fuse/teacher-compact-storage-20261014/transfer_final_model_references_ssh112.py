"""Transfer four original registered forward files once, within input budget."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent if '__file__' in globals() else None
ROOT = Path('/home/lbin/rbf-teacher-final-model-reference-20261015')
INPUT = Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def allocation(roots):
    blocks = {}
    for root in roots:
        for path in root.rglob('*'):
            if path.is_file() and not path.is_symlink():
                s = path.stat(); blocks[s.st_dev, s.st_ino] = s.st_blocks*512
    return sum(blocks.values())


def numeric_job_quiescent(root, running_containers, proc_root=Path('/proc')):
    name = 'rbf-teacher-sequence0010-numeric-20261015'
    if name in running_containers or root.is_symlink():
        return False
    if not root.exists():
        return True
    terminal_path = root/'supervisor-terminal.json'
    supervisor_path = root/'supervisor.json'
    if not terminal_path.is_file() or not supervisor_path.is_file():
        return False
    terminal = json.loads(terminal_path.read_bytes())
    supervisor = json.loads(supervisor_path.read_bytes())
    pid = supervisor.get('pid')
    return (type(pid) is int and pid > 0 and not (proc_root/str(pid)).exists()
            and terminal.get('container_name') == name
            and type(terminal.get('returncode')) is int)


def receive(expected_sha):
    import fcntl
    import resource
    import shutil
    import signal
    os.sched_setaffinity(0, {1}); os.nice(10)
    resource.setrlimit(resource.RLIMIT_AS, (2*1024**3, 2*1024**3))
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['NVIDIA_VISIBLE_DEVICES'] = 'void'
    def timeout(*_):
        raise TimeoutError('600-second reference transport wall bound')
    signal.signal(signal.SIGALRM, timeout); signal.alarm(600)
    raw = sys.stdin.buffer.readline(128*1024)
    assert hashlib.sha256(raw).hexdigest() == expected_sha
    manifest = json.loads(raw)
    entries = {x['key']+'.jsonl':x for x in manifest['assets']}
    assert set(entries) == {'predictions-rank'+str(i)+'.jsonl' for i in range(4)}
    assert sum(x['bytes'] for x in entries.values()) == manifest['total_bytes'] == 93178447
    proof = json.loads((INPUT/'transfer-result.json').read_bytes())
    assert proof['status'] == 'completed' and proof['full_input_transfer_verified'] is True
    assert proof['verified_files'] == 32692
    assert sha(INPUT/'input-manifest.json') == proof['manifest_sha256'] == '5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de'
    lock = (INPUT/'receiver.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    running = subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
    assert numeric_job_quiescent(Path('/home/lbin/rbf-teacher-sequence0010-numeric-20261015'), running), 'CPU1 numeric job not proven quiescent; no overlap'
    assert not ROOT.exists() and not ROOT.is_symlink(), 'preserve prior reference transfer'
    old = Path('/home/lbin/rbf-teacher-seed1337-inputs-20261015.partial')
    assert allocation([INPUT, old]) + 128*1024**2 < 4*1024**3
    collector = Path('/home/lbin/rbf-teacher-rank6-compact-20261015')
    remaining = max(0,48*1024**3-allocation([collector]))
    free = shutil.disk_usage(ROOT.parent).free
    assert free > remaining + 128*1024**2 + 8*1024**3
    mem = {x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()}
    assert mem['MemAvailable'] > 4*1024**3
    ROOT.mkdir(); (ROOT/'reference-manifest.json').write_bytes(raw)
    result = {'status':'running','started_at':time.time(),'manifest_sha256':expected_sha,
              'CPU_affinity':[1],'RAM_limit_bytes':2*1024**3,'CUDA_disabled':True,
              'max_reference_bytes':128*1024**2,'aggregate_input_cap_bytes':4*1024**3,
              'free_reserve_bytes':8*1024**3,'wall_seconds':600,'scientific_acceptance':False}
    (ROOT/'started.json').write_text(json.dumps(result))
    print(json.dumps({'stage':'ready','manifest_sha256':expected_sha}),flush=True)
    try:
        seen = set()
        with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
            for member in archive:
                assert member.isfile() and not member.issparse() and member.name in entries and member.name not in seen
                spec = entries[member.name]; assert member.size == spec['bytes']
                target = ROOT/member.name; h = hashlib.sha256(); size = 0
                with archive.extractfile(member) as src, target.open('xb') as dst:
                    for block in iter(lambda:src.read(1024**2),b''):
                        size += len(block); assert size <= spec['bytes']
                        assert shutil.disk_usage(ROOT).free > 8*1024**3 + len(block)
                        dst.write(block); h.update(block)
                assert size == spec['bytes'] and h.hexdigest() == sha(target) == spec['sha256']
                seen.add(member.name)
        assert seen == set(entries)
        assert allocation([INPUT,old,ROOT]) < 4*1024**3
        result.update(status='completed',verified_files=len(seen),verified_bytes=93178447)
    except BaseException as error:
        result.update(status='failed',error_type=type(error).__name__,error=str(error))
        raise
    finally:
        result['finished_at'] = time.time()
        (ROOT/'terminal.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)


def send():
    output = HERE/'final-model-reference-transfer.json'
    assert not output.exists(), 'preserve prior attempt'
    manifest = json.loads((HERE/'final-model-reference-preflight.json').read_bytes())
    raw = json.dumps(manifest,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    digest = hashlib.sha256(raw).hexdigest()
    source = Path(__file__).read_text()
    command = source + '\nreceive('+repr(digest)+')\n'
    p = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
                          'python3 -c '+shlex.quote(command)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    record = {'manifest_sha256':digest,'launcher_sha256':hashlib.sha256(source.encode()).hexdigest(),
              'scientific_acceptance':False}
    try:
        p.stdin.write(raw);p.stdin.flush()
        ready = json.loads(p.stdout.readline()); assert ready == {'stage':'ready','manifest_sha256':digest}
        with tarfile.open(fileobj=p.stdin,mode='w|') as archive:
            for spec in manifest['assets']:
                path = Path(spec['path']); assert path.stat().st_size == spec['bytes'] and sha(path) == spec['sha256']
                info = tarfile.TarInfo(spec['key']+'.jsonl');info.size=spec['bytes'];info.mode=0o644
                with path.open('rb') as src:archive.addfile(info,src)
    except BaseException as error:
        record.update(client_error_type=type(error).__name__,client_error=str(error))
    finally:
        try:p.stdin.close()
        except BrokenPipeError:pass
        p.stdin=None
    stdout,stderr=p.communicate(timeout=60)
    record.update(returncode=p.returncode,stdout=stdout.decode(),stderr=stderr.decode())
    with output.open('x') as dst:json.dump(record,dst,indent=2)
    print(json.dumps(record),flush=True)
    if p.returncode or 'client_error' in record:raise SystemExit(1)


if __name__ == '__main__' and '__file__' in globals():
    send()
