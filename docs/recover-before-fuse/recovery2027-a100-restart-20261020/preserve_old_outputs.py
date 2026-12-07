"""Archive only the two explicitly authorized old validation processes."""
import os,pathlib,json,signal,time,tarfile,hashlib,shutil
from clearml import Task
T=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='preserve old validation outputs',auto_connect_frameworks=False,auto_connect_arg_parser=False)
T.output_uri='http://10.100.34.118:8081'
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
# No GPU computation, framework import, or device allocation.
TARGETS={'ca8d340ca57e':('7c9beb09c18e48999fd94e0047c81b74','paired_projection_real_replay.py'),'d88b9ab2da6b':('4623f764376546d7a82794405321e66a','paired_combined_real_replay.py')}
out=pathlib.Path('/tmp/preserved-old-rbf');out.mkdir(exist_ok=False)
records=[]
for hostname,(task_id,entry) in TARGETS.items():
 matches=[]
 for p in pathlib.Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   cmd=(p/'cmdline').read_bytes().split(b'\0')
   if not any(x.endswith(('/'+entry).encode()) or x==entry.encode() for x in cmd):continue
   if (p/'root/etc/hostname').read_text().strip()!=hostname:continue
   matches.append(p)
  except (OSError,PermissionError):continue
 assert len(matches)==1,(hostname,[str(p) for p in matches])
 p=matches[0];pid=int(p.name);root=p/'root/output'
 assert root.is_dir() and shutil.disk_usage(out).free>sum(f.stat().st_size for f in root.iterdir() if f.is_file())+2*1024**3
 os.kill(pid,signal.SIGSTOP)
 try:
  for _ in range(50):
   if '\nState:\tT' in (p/'status').read_text():break
   time.sleep(.1)
  else:raise RuntimeError('target did not stop')
  files=[];archive=out/(task_id+'.tar.gz')
  with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
   for f in sorted(root.iterdir()):
    assert f.is_file() and not f.is_symlink(),str(f)
    h=hashlib.sha256()
    with f.open('rb') as src:
     for chunk in iter(lambda:src.read(1048576),b''):h.update(chunk)
    files.append({'name':f.name,'bytes':f.stat().st_size,'sha256':h.hexdigest()});tar.add(f,arcname=f.name,recursive=False)
 finally:os.kill(pid,signal.SIGCONT)
 # Re-read every archived member before publishing; preserve rollback journals.
 with tarfile.open(archive) as tar:
  for row in files:
   h=hashlib.sha256();src=tar.extractfile(row['name']);size=0
   for chunk in iter(lambda:src.read(1048576),b''):h.update(chunk);size+=len(chunk)
   assert size==row['bytes'] and h.hexdigest()==row['sha256']
 h=hashlib.sha256()
 with archive.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 record={'old_task':task_id,'hostname':hostname,'pid':pid,'files':files,'archive_sha256':h.hexdigest(),'archive_bytes':archive.stat().st_size,'snapshot_kind':'paused-process raw files including SQLite journals; no recovery or scientific acceptance'}
 T.upload_artifact(task_id,artifact_object=archive,wait_on_upload=True)
 records.append(record);print(json.dumps(record),flush=True)
receipt=out/'preservation.json';receipt.write_text(json.dumps(records,indent=2));T.upload_artifact('preservation',artifact_object=receipt,wait_on_upload=True)
