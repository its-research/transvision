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

HERE = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/teacher-compact-storage-20261014')
LOCAL = Path(__file__).resolve().parent if '__file__' in globals() else None
ROOT = Path('/home/lbin/rbf-teacher-final-model-reference-20261028')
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
    import shutil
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
    assert not ROOT.exists() and not ROOT.is_symlink(), 'preserve prior reference transfer'
    assert not Path('/home/lbin/rbf-teacher-final-model-reference-20261015').exists(), 'old reference copy exists; inspect and reuse, never duplicate silently'
    old = Path('/home/lbin/rbf-teacher-seed1337-inputs-20261015.partial')
    assert allocation([INPUT, old]) + 128*1024**2 < 4*1024**3
    free = shutil.disk_usage(ROOT.parent).free
    assert free > 128*1024**2 + 8*1024**3
    mem = {x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()}
    assert mem['MemAvailable'] > 4*1024**3
    ROOT.mkdir(); (ROOT/'reference-manifest.json').write_bytes(raw)
    result = {'status':'running','started_at':time.time(),'manifest_sha256':expected_sha,
              'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),'new_CPU_RAM_BLAS_affinity_CUDA_limits':False,
              'max_reference_bytes':128*1024**2,'aggregate_input_cap_bytes':4*1024**3,
              'free_reserve_bytes':8*1024**3,'scientific_acceptance':False}
    (ROOT/'started.json').write_text(json.dumps(result))
    print(json.dumps({'stage':'ready','manifest_sha256':expected_sha}),flush=True)
    try:
        seen = set()
        with tarfile.open(fileobj=sys.stdin.buffer,mode='r|',ignore_zeros=True) as archive:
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


def send(authorization_path):
    auth=json.loads(Path(authorization_path).read_bytes())
    assert auth['scope']=='four_original_final_model_forward_references_to112_once'
    assert auth['approved'] is True and auth['direct_human_reply_received'] is True
    assert auth['execution_count']==1 and auth['bytes']==93178447
    assert auth['destination']==str(ROOT)
    assert auth['entry_sha256']==sha(Path(__file__))
    assert sha(HERE/'final-model-reference-preflight.json')=='04bdc2b0934cc54e976fe31035b025b0a935b1ca66afd9387e553c26baf2f6e0'
    output = LOCAL/'final-model-reference-unrestricted-transfer-20261028.json'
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
    stdout,stderr=p.communicate()
    record.update(returncode=p.returncode,stdout=stdout.decode(),stderr=stderr.decode())
    with output.open('x') as dst:json.dump(record,dst,indent=2)
    print(json.dumps(record),flush=True)
    if p.returncode or 'client_error_type' in record:raise SystemExit(1)




def preflight():
    assert sha(HERE/'final-model-reference-preflight.json')=='04bdc2b0934cc54e976fe31035b025b0a935b1ca66afd9387e553c26baf2f6e0'
    m=json.loads((HERE/'final-model-reference-preflight.json').read_bytes())
    for row in m['assets']:
        f=Path(row['path']);assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256']
    code=r"""
from pathlib import Path
import json,os,shutil
base=Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015');old=Path('/home/lbin/rbf-teacher-seed1337-inputs-20261015.partial');refs=Path('/home/lbin/rbf-teacher-final-model-reference-20261028')
p=json.loads((base/'transfer-result.json').read_bytes());assert p['status']=='completed' and p['full_input_transfer_verified'] and p['verified_files']==32692
assert not refs.exists() and not Path('/home/lbin/rbf-teacher-final-model-reference-20261015').exists()
blocks={}
for root in (base,old):
 for f in root.rglob('*'):
  if f.is_file() and not f.is_symlink():
   s=f.stat();blocks[s.st_dev,s.st_ino]=s.st_blocks*512
allocated=sum(blocks.values());free=shutil.disk_usage(refs.parent).free
assert allocated+128*1024**2<4*1024**3 and free>8*1024**3+128*1024**2
print(json.dumps({'disk_free':free,'existing_input_allocated_bytes':allocated,'original_input_budget_bytes':4*1024**3,'original_reference_byte_ceiling':128*1024**2,'existing_reserve_bytes':8*1024**3,'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),'new_limits':False,'files_transferred':False}))
"""
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],capture_output=True,text=True)
    assert r.returncode==0,'Read-only reference capacity preflight failed; do not transfer'
    return {'source4_SHA_passed':True,'total_bytes':93178447,'original_forward_rows':229212,'resources':json.loads(r.stdout),'authorization_still_required':True,'export_started':False}

if __name__ == '__main__' and '__file__' in globals():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--authorization',type=Path);a=ap.parse_args()
    if a.preflight_only:print(json.dumps(preflight()))
    else:
        assert a.authorization is not None,'Explicit once-only original-reference data export authorization required'
        send(a.authorization)

