"""Preserve three rebuildable user dependency caches; never delete source files."""
from pathlib import Path, PurePosixPath
import datetime
import hashlib
import json
import shlex
import subprocess
import tarfile

BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = BASE/'112-dependency-cache-preservation-20261028T0455'
INVENTORY = r'''
from pathlib import Path
import os,stat,hashlib,json,subprocess
root=Path('/home/lbin/.cache');names=['virtualenv','pypoetry-conda-lock','pip']
assert not any(p.is_symlink() for p in (root,*root.parents))
active=subprocess.check_output(['ps','-eo','comm='],text=True).splitlines()
assert not set(active)&{'pip','pip3','poetry','virtualenv','conda'},'Dependency cache may be active'
rows={}
def add(p):
 s=p.lstat();name=p.relative_to(root).as_posix();kind='directory' if stat.S_ISDIR(s.st_mode) else 'regular' if stat.S_ISREG(s.st_mode) else 'symlink' if stat.S_ISLNK(s.st_mode) else None
 assert kind is not None and s.st_uid==1000
 row={'type':kind,'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'uid':s.st_uid,'gid':s.st_gid,'mode':stat.S_IMODE(s.st_mode),'identity':[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]}
 if kind=='regular':
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1024**2),b''):h.update(b)
  row['sha256']=h.hexdigest();after=p.stat();assert row['identity']==[after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns]
 if kind=='symlink':row['target']=os.readlink(p)
 rows[name]=row
for name in names:
 p=root/name;assert p.is_dir() and not p.is_symlink();add(p)
 for directory,dirs,files in os.walk(p,followlinks=False):
  for child in sorted(set(dirs+files)):add(Path(directory)/child)
print(json.dumps({'root':str(root),'selected_cache_directories':names,'members':rows,'no_source_or_model_or_environment_directory_selected':True}))
'''


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def snapshot():
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                             'lbin@10.100.35.112','python3 -c '+shlex.quote(INVENTORY)],
                            capture_output=True, text=True)
    assert result.returncode == 0, 'Preserve evidence, no cleanup or retry'
    return json.loads(result.stdout)


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    path.chmod(0o600)


def main():
    assert not OUT.exists()
    OUT.mkdir(mode=0o700)
    before = snapshot()
    save(OUT/'source-before.json', before)
    archive = OUT/'dependency-caches.tar.gz'
    with archive.open('xb') as target:
        archive.chmod(0o600)
        result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
            'lbin@10.100.35.112',
            'tar --hard-dereference -czf - -C /home/lbin/.cache virtualenv pypoetry-conda-lock pip'],
            stdout=target, stderr=subprocess.PIPE)
    save(OUT/'archive-transfer-observed-exit.json', {
        'observed_SSH_exit_code': result.returncode,
        'stderr': result.stderr.decode(errors='replace'), 'source_files_deleted': False})
    assert result.returncode == 0, 'Preserve partial archive; no cleanup or retry'
    after = snapshot()
    save(OUT/'source-after.json', after)
    assert before == after, 'Cache changed; preserve both snapshots, do not clean'
    expected = before['members']
    seen = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            name = member.name.rstrip('/')
            rel = PurePosixPath(name)
            assert not rel.is_absolute() and '..' not in rel.parts
            assert name in expected and name not in seen
            seen.add(name)
            row = expected[name]
            assert member.uid == row['uid'] and member.gid == row['gid']
            assert member.mode == row['mode']
            if row['type'] == 'regular':
                assert member.isfile() and member.size == row['bytes']
                h = hashlib.sha256()
                with tar.extractfile(member) as stream:
                    for data in iter(lambda: stream.read(1024**2), b''):
                        h.update(data)
                assert h.hexdigest() == row['sha256']
            elif row['type'] == 'directory':
                assert member.isdir()
            else:
                assert member.issym() and member.linkname == row['target']
    assert seen == set(expected)
    proof = {'at': datetime.datetime.now().astimezone().isoformat(),
             'archive': str(archive), 'archive_bytes': archive.stat().st_size,
             'archive_sha256': sha(archive), 'members': len(seen),
             'regular_files': sum(r['type']=='regular' for r in expected.values()),
             'regular_bytes': sum(r['bytes'] for r in expected.values() if r['type']=='regular'),
             'all_original_file_SHA_and_member_metadata_verified': True,
             'source_identity_and_SHA_before_after_equal': True,
             'source_before_sha256': sha(OUT/'source-before.json'),
             'source_after_sha256': sha(OUT/'source-after.json'),
             'actual_SSH_transfer_exit_code': result.returncode,
             'existing_experiments_or_images_modified': False,
             'source_files_deleted': False, 'cleanup_executed': False,
             'numeric_execution': False, 'full_A_K_complete': False}
    save(OUT/'complete-cache-backup-full-SHA-readback.json', proof)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
