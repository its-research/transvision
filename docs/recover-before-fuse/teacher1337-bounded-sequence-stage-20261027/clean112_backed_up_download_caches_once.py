"""Relocate only fully backed-up pip/Poetry download caches, retaining all experiments."""
from pathlib import Path
import datetime
import hashlib
import json
import shlex
import subprocess

BASE = Path('/Volumes/Data/test/recover-before-fuse')
BACKUP = BASE/'112-dependency-cache-preservation-20261028T0455'
REMOTE = r'''
from pathlib import Path,PurePosixPath
import json,os,stat,hashlib,shutil,subprocess,time
payload=json.load(__import__('sys').stdin);root=Path('/home/lbin/.cache')
prefixes=('pip','pypoetry-conda-lock/cache')
assert os.getuid()==1000 and payload['backup_complete'] is True
assert not any(p.is_symlink() for p in (root,*root.parents))
selected={name:row for name,row in payload['members'].items() if any(name==p or name.startswith(p+'/') for p in prefixes)}
assert selected and all(PurePosixPath(n).parts[0] in ('pip','pypoetry-conda-lock') and '..' not in PurePosixPath(n).parts for n in selected)
assert all(r['type'] in ('regular','directory') and r['uid']==1000 for r in selected.values())
processes=subprocess.check_output(['ps','-eo','comm='],text=True).splitlines()
assert not set(processes)&{'pip','pip3','poetry','virtualenv','conda'},'Installer may be using cache'
busy=[];unreadable=[]
for process in Path('/proc').iterdir():
 if not process.name.isdigit():continue
 try:
  if process.stat().st_uid!=1000:continue
  for fd in (process/'fd').iterdir():
   try:target=os.readlink(fd)
   except FileNotFoundError:continue
   if any(target==str(root/p) or target.startswith(str(root/p)+'/') for p in prefixes):busy.append({'PID':int(process.name),'cache_path':target})
 except (FileNotFoundError,ProcessLookupError):continue
 except PermissionError:unreadable.append(int(process.name))
assert not busy,'Cache has an active open owner'
# Unknown open-file ownership is not permission to delete.
assert not unreadable,'Cannot prove cache open-file ownership'
current=set()
for prefix in prefixes:
 p=root/prefix;assert p.is_dir() and not p.is_symlink();current.add(prefix)
 for directory,dirs,files in os.walk(p,followlinks=False):
  for name in dirs+files:current.add((Path(directory)/name).relative_to(root).as_posix())
assert current==set(selected),'Cache membership changed; preserve it'
def identity(s):return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
for name,row in selected.items():
 p=root/name;s=p.lstat();assert not p.is_symlink() and s.st_uid==1000 and identity(s)==row['identity']
 assert (stat.S_ISREG(s.st_mode) if row['type']=='regular' else stat.S_ISDIR(s.st_mode))
 if row['type']=='regular':
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1024**2),b''):h.update(b)
  assert h.hexdigest()==row['sha256'] and identity(p.stat())==row['identity']
job=Path('/home/lbin/rbf-backed-up-download-cache-cleanup-20261028T0503');job.mkdir()
before=shutil.disk_usage(root).free;removed=[]
with (job/'removed-cache-files.jsonl').open('x') as journal:
 for name,row in sorted(selected.items()):
  if row['type']!='regular':continue
  p=root/name;assert identity(p.stat())==row['identity'];p.unlink()
  removed.append(name);journal.write(json.dumps({'path':str(p),'backup_original_SHA':row['sha256']})+'\n');journal.flush()
 for name,row in sorted(selected.items(),key=lambda kv:len(PurePosixPath(kv[0]).parts),reverse=True):
  if row['type']=='directory':(root/name).rmdir()
result={'at':time.time(),'removed_backed_up_download_cache_files':len(removed),'removed_regular_bytes':sum(selected[n]['bytes'] for n in removed),'free_bytes_before':before,'free_bytes_after':shutil.disk_usage(root).free,'backup_archive_SHA':payload['backup_archive_SHA'],'virtualenv_cache_preserved':(root/'virtualenv').is_dir(),'experiment_inputs_models_images_containers_and_failed_outputs_modified':False,'primary_source_data_deleted':False,'numeric_execution':False,'automatic_retry':False}
with (job/'terminal.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result))
'''


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def main():
    proof = json.loads((BACKUP/'complete-cache-backup-full-SHA-readback.json').read_bytes())
    assert proof['actual_SSH_transfer_exit_code'] == 0
    assert proof['all_original_file_SHA_and_member_metadata_verified']
    assert proof['source_identity_and_SHA_before_after_equal']
    assert sha(Path(proof['archive'])) == proof['archive_sha256']
    assert sha(BACKUP/'source-before.json') == proof['source_before_sha256']
    snapshot = json.loads((BACKUP/'source-before.json').read_bytes())
    claim = BACKUP/'download-cache-cleanup-requested-once.json'
    with claim.open('x') as stream:
        json.dump({'at': datetime.datetime.now().astimezone().isoformat(),
                   'scope': 'previously requested112 disk cleanup;only backed-up pip and Poetry download caches',
                   'archive_sha256': proof['archive_sha256'],
                   'entry_sha256': sha(Path(__file__)),
                   'virtualenv_cache_not_selected': True,
                   'source_data_or_experiment_deletion_authorized': False}, stream, indent=2)
    payload = {'members': snapshot['members'], 'backup_complete': True,
               'backup_archive_SHA': proof['archive_sha256']}
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
        input=json.dumps(payload), capture_output=True, text=True)
    with (BACKUP/'download-cache-cleanup-observed-exit.json').open('x') as stream:
        json.dump({'at': datetime.datetime.now().astimezone().isoformat(),
                   'SSH_observed_exit_code': result.returncode, 'stdout': result.stdout,
                   'stderr': result.stderr, 'automatic_retry': False}, stream, indent=2)
    assert result.returncode == 0, 'Retain backup and inspect same remote journal; no retry'
    proof = json.loads(result.stdout)
    assert proof['primary_source_data_deleted'] is False
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
