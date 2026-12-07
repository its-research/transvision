"""Collect the same source attempt after its real exit, then recheck all7 bytes.

No HTTP restart, new source attempt, numerical execution or source deletion.
"""
from pathlib import Path, PurePosixPath
import argparse
import base64
import datetime
import hashlib
import json
import shlex
import shutil
import subprocess
import tarfile

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
ROOT = '/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225'
METADATA = r'''
from pathlib import Path
import base64,hashlib,json
root=Path('/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225');term=root/'source-stream-supervisor-terminal.json'
if not term.exists():
 print(json.dumps({'terminal':False,'source_attempt_restarted':False}));raise SystemExit(0)
names=['stream_original_archive_selected_sequence.py','rank2-original-member-inventory.json','source-stream-execution-contract.json','source-stream-resource-admission.json','source-stream-supervisor.json','source-stream-supervisor-terminal.json','source-stream-progress.log','selected0084/source-stream-started.json','selected0084/stream-verified-pending-registered-recheck.json','selected0084/source-stream-failure.json']
files={}
for name in names:
 f=root/name
 if not f.exists():continue
 assert f.is_file() and not any(p.is_symlink() for p in (f,*f.parents)) and f.stat().st_size<2*1024**2
 raw=f.read_bytes();files[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
print(json.dumps({'terminal':True,'files':files,'source_attempt_restarted':False,'source_deleted':False}))
'''
TRANSFER = r'''
from pathlib import Path
import hashlib,json,sys,tarfile
root=Path('/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225');source=root/'selected0084'
assert json.loads((root/'source-stream-supervisor-terminal.json').read_text())['observed_source_exit_code']==0
receipt=json.loads((source/'stream-verified-pending-registered-recheck.json').read_text());assert receipt['all_original_file_members_SHA_passed']==42
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|',format=tarfile.USTAR_FORMAT) as tar:
 for row in receipt['selected_members']:
  name=row['path'];assert Path(name).name==name;f=source/name
  assert f.is_file() and not any(p.is_symlink() for p in (f,*f.parents))
  before=f.stat();assert before.st_size==row['bytes']
  tar.add(f,arcname=name,recursive=False)
  after=f.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
'''


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


class HashReader:
    def __init__(self, stream, maximum):
        self.stream = stream
        self.maximum = maximum
        self.count = 0
        self.h = hashlib.sha256()

    def read(self, n):
        assert 0 <= n <= 16 * 1024**2
        b = self.stream.read(n)
        self.count += len(b)
        assert self.count <= self.maximum
        self.h.update(b)
        return b


def main():
    from clearml import Task
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    out = a.output.absolute()
    assert out.is_relative_to(BASE) and not out.exists()
    assert out.parent.is_dir() and not any(p.is_symlink() for p in (out, *out.parents))
    candidate = json.loads((P / 'rank2-sequence0084-internal-stream-source-candidate-contract.json').read_bytes())
    inventory_path = Path(candidate['source_inventory']['path'])
    assert sha(inventory_path) == candidate['source_inventory']['sha256']
    inventory = json.loads(inventory_path.read_bytes())
    expected = {PurePosixPath(r['name']).name:r for r in inventory['files'] if r['name'].startswith('rank-2/0084/')}
    assert len(expected) == 7
    assert inventory['rank'] == candidate['rank'] == 2
    assert all(PurePosixPath(row['name']).parts[0] == 'rank-2' for row in expected.values())
    r = subprocess.run(['ssh','-C','-o','BatchMode=yes','-o','ConnectTimeout=10',
                        'lbin@10.100.35.112','python3 -c '+shlex.quote(METADATA)],
                       capture_output=True, text=True)
    assert r.returncode == 0, 'Read-only observation failed; no source retry'
    remote = json.loads(r.stdout)
    if not remote['terminal']:
        print(json.dumps(remote))
        return
    out.mkdir()
    control_pins = {}
    for name, pin in remote['files'].items():
        rel = PurePosixPath(name)
        assert not rel.is_absolute() and '..' not in rel.parts
        raw = base64.b64decode(pin['base64'], validate=True)
        assert len(raw) == pin['bytes'] and hashlib.sha256(raw).hexdigest() == pin['sha256']
        f = out / 'source-controls' / rel
        f.parent.mkdir(exist_ok=True, parents=True)
        with f.open('xb') as stream:
            stream.write(raw)
        assert sha(f) == pin['sha256']
        control_pins[name] = {'path':str(f),'bytes':len(raw),'sha256':pin['sha256']}
    save(out / 'all-source-controls-full-SHA-readback.json', control_pins)
    terminal = json.loads(Path(control_pins['source-stream-supervisor-terminal.json']['path']).read_bytes())
    if terminal['observed_source_exit_code'] != 0:
        save(out / 'source-failure-retained.json', {'terminal':terminal,'automatic_retry':False})
        raise RuntimeError('Original source stream failed; evidence retained, no retry')
    assert control_pins['rank2-original-member-inventory.json']['sha256'] == candidate['source_inventory']['sha256']
    checks = json.loads((P / 'original-stream-transport-software-checks.json').read_bytes())
    assert control_pins['stream_original_archive_selected_sequence.py']['sha256'] == checks['candidate_sha256']
    stream = json.loads(Path(control_pins['selected0084/stream-verified-pending-registered-recheck.json']['path']).read_bytes())
    assert stream['sequence'] == '0084' and stream['complete_archive_bytes'] == candidate['registered_archive_bytes']
    assert stream['complete_archive_sha256'] == candidate['registered_archive_sha256']
    assert stream['all_original_file_members_SHA_passed'] == 42 and stream['all_original_directory_members_checked'] == 7
    selected = {row['path']:row for row in stream['selected_members']}
    assert set(selected) == set(expected)
    for name, row in expected.items():
        assert selected[name]['bytes'] == row['bytes'] and selected[name]['sha256'] == row['sha256']
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    task.reload()
    artifact = task.artifacts['replay-rank2']
    assert str(task.status) == 'completed'
    assert artifact.size == stream['complete_archive_bytes'] and artifact.hash == stream['complete_archive_sha256']
    required = sum(row['bytes'] for row in expected.values())
    assert shutil.disk_usage(out).free > required + 120 * 1024**3
    destination = out / 'original0084'
    destination.mkdir()
    with (out / 'SSH-source-transfer-stderr.log').open('xb') as error_log:
        child = subprocess.Popen(['ssh','-C','-o','BatchMode=yes','-o','ConnectTimeout=10',
                                  'lbin@10.100.35.112','python3 -c '+shlex.quote(TRANSFER)],
                                 stdout=subprocess.PIPE, stderr=error_log)
        reader = HashReader(child.stdout, required + 1024**2)
        seen = set()
        with tarfile.open(fileobj=reader, mode='r|', ignore_zeros=True) as tar:
            for member in tar:
                assert member.isfile() and member.name in expected and member.name not in seen
                pin = expected[member.name]
                assert member.size == pin['bytes']
                target = destination / member.name
                h = hashlib.sha256()
                count = 0
                with target.open('xb') as target_stream:
                    source = tar.extractfile(member)
                    for block in iter(lambda: source.read(1024**2), b''):
                        count += len(block)
                        assert count <= pin['bytes']
                        h.update(block)
                        target_stream.write(block)
                assert count == pin['bytes'] and h.hexdigest() == pin['sha256']
                seen.add(member.name)
        while reader.read(1024**2):
            pass
        code = child.wait()
    assert code == 0 and seen == set(expected)
    copied = []
    for name, row in expected.items():
        f = destination / name
        assert f.stat().st_size == row['bytes'] and sha(f) == row['sha256']
        copied.append({'path':str(f),'archive_member':row['name'],'bytes':row['bytes'],'sha256':row['sha256']})
    for pin in control_pins.values():
        assert sha(pin['path']) == pin['sha256']
    save(out / 'sequence0084-original-source-terminal-readback.json', {
        'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0084','rank':inventory['rank'],
        'source_task':task.id,'registered_archive_bytes_before_and_after':artifact.size,
        'registered_archive_SHA_before_and_after':artifact.hash,
        'complete_original_archive_stream_SHA_passed':True,'all42_original_file_member_SHA_passed':True,
        'all7_original_directory_members_checked':True,'all7_selected_files_external_full_SHA_readback':copied,
        'actual_SSH_transfer_exit_code':code,'custom_SSH_tar_bytes':reader.count,
        'custom_SSH_tar_SHA_not_original_archive':reader.h.hexdigest(),
        'input_source_bytes_ready_for_later_numeric_admission':True,
        'numeric_execution':False,'teacher_target_accepted':False,'source_deleted':False,
        'full46_accepted':False,'full_A_K_complete':False,'automatic_retry':False})
    print(json.dumps({'sequence0084_complete_original_source_bytes_ready':True,
                      'receipt':str(out / 'sequence0084-original-source-terminal-readback.json'),
                      'selected_payload_bytes':required,'numeric_execution':False}))


if __name__ == '__main__':
    main()
