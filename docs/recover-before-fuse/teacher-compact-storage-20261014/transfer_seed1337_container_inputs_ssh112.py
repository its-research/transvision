"""Stream pinned original cache inputs once; no tar cache or full cohort copy."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/Volumes/Data/test/recover-before-fuse')
REMOTE = '/home/lbin/rbf-teacher-seed1337-inputs-20261015'
CODE = r'''
import sys,os,json,hashlib,resource,shutil,tarfile,signal,time
from pathlib import Path
signal.alarm(600)
os.sched_setaffinity(0,{1});os.nice(10)
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['NVIDIA_VISIBLE_DEVICES']='void'
line=sys.stdin.buffer.readline(16*1024**2)
manifest=json.loads(line);root=Path('/home/lbin/rbf-teacher-seed1337-inputs-20261015')
partial=root.with_name(root.name+'.partial');maximum=4*1024**3;reserve=8*1024**3
assert not root.exists() and not root.is_symlink() and not partial.exists() and not partial.is_symlink()
assert manifest['kind']=='teacher_seed1337_original_cache_inputs_v1' and manifest['seed']==1337
entries={r['name']:r for r in manifest['files']};assert len(entries)==len(manifest['files'])==32692
assert sum(r['bytes'] for r in entries.values())==manifest['total_bytes']<maximum
for name in entries:
 p=Path(name);assert not p.is_absolute() and '..' not in p.parts and '\\' not in name
 assert p.parts[0] in ('artifacts','receipts')
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>4*1024**3
collector=Path('/home/lbin/rbf-teacher-rank6-compact-20261015')
used=sum(p.stat().st_blocks*512 for p in collector.rglob('*') if p.is_file())
remaining=max(0,48*1024**3-used)
free=shutil.disk_usage(root.parent).free
assert free>remaining+maximum+reserve,'combined collector/input storage reserve unavailable'
partial.mkdir();seen=set();total=0;started=time.time()
def progress(value):
 value=dict(value,observed_at=time.time())
 (partial/'transfer-progress.json').write_text(json.dumps(value))
 print(json.dumps(value),flush=True)
try:
 with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
  for member in archive:
   assert member.isfile() and not member.issparse() and member.name in entries and member.name not in seen
   entry=entries[member.name];assert member.size==entry['bytes']
   target=partial/member.name;target.parent.mkdir(parents=True,exist_ok=True)
   h=hashlib.sha256();n=0
   with archive.extractfile(member) as src,target.open('xb') as dst:
    for block in iter(lambda:src.read(1024**2),b''):
     n+=len(block);total+=len(block)
     assert n<=entry['bytes'] and total<=maximum
     assert shutil.disk_usage(partial).free>len(block)+reserve
     dst.write(block);h.update(block)
   assert n==entry['bytes'] and h.hexdigest()==entry['sha256'],'transport member SHA mismatch'
   # Independent stored-byte readback, after the writer closed.
   check=hashlib.sha256()
   with target.open('rb') as src:
    for block in iter(lambda:src.read(1024**2),b''):check.update(block)
   assert check.hexdigest()==entry['sha256'],'stored member SHA mismatch'
   seen.add(member.name)
   if len(seen)%500==0:progress({'stage':'input_stored_byte_verified','files':len(seen),'bytes':total})
 assert seen==set(entries) and total==manifest['total_bytes']
 (partial/'input-manifest.json').write_bytes(line)
 result={'status':'completed','files':len(seen),'bytes':total,'manifest_sha256':hashlib.sha256(line).hexdigest(),
  'all_transferred_and_stored_bytes_verified':True,'CPU_affinity':sorted(os.sched_getaffinity(0)),
  'address_space_limit':resource.getrlimit(resource.RLIMIT_AS),'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES'],
  'max_storage_bytes':maximum,'free_reserve_bytes':reserve,'free_before':free,'free_after':shutil.disk_usage(partial).free,
  'wall_seconds':time.time()-started,'scientific_acceptance':False,'full_teacher_target_acceptance':False}
 (partial/'transfer-result.json').write_text(json.dumps(result,indent=2))
 partial.rename(root);print(json.dumps(result),flush=True)
except BaseException as e:
 result={'status':'failed','type':type(e).__name__,'error':str(e),'files':len(seen),'bytes':total,'scientific_acceptance':False}
 (partial/'transfer-failure.json').write_text(json.dumps(result));print(json.dumps(result),flush=True);raise
'''


def main():
    out = HERE/'seed1337-container-input-transfer.json'
    if out.exists(): raise FileExistsError('prior transfer record preserved')
    raw = (HERE/'seed1337-container-input-manifest.json').read_bytes()
    manifest = json.loads(raw)
    process = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(CODE)],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    # Remote progress is under 16 KiB. No archive is materialized locally or remotely.
    try:
        process.stdin.write(raw+b'\n');process.stdin.flush()
        with tarfile.open(fileobj=process.stdin,mode='w|') as archive:
            for entry in manifest['files']:
                path = ORIGINAL/entry['name']
                if path.stat().st_size != entry['bytes']: raise ValueError('source size changed')
                info = tarfile.TarInfo(entry['name']);info.size=entry['bytes'];info.mode=0o644
                with path.open('rb') as src: archive.addfile(info,src)
        process.stdin.close();process.stdin=None
        stdout,stderr=process.communicate(timeout=60)
    except BaseException:
        if process.stdin:
            try: process.stdin.close()
            except BrokenPipeError: pass
            process.stdin=None
        stdout,stderr=process.communicate(timeout=60)
        record=dict(returncode=process.returncode,stdout=stdout.decode(),stderr=stderr.decode(),client_failed=True)
        with out.open('x') as stream:json.dump(record,stream,indent=2)
        print(json.dumps(record),flush=True)
        raise
    record=dict(returncode=process.returncode,stdout=stdout.decode(),stderr=stderr.decode(),
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(raw+b'\n').hexdigest(),remote_root=REMOTE)
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record),flush=True)
    if process.returncode:raise SystemExit(process.returncode)


if __name__=='__main__':main()
