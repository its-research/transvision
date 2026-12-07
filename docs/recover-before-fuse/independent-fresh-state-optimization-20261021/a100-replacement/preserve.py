import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['NVIDIA_VISIBLE_DEVICES']='void'
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from clearml import Task
from pathlib import Path
import hashlib,json,tarfile,io
T=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='preserve independent audit before authorized replacement',auto_connect_frameworks=False,auto_connect_arg_parser=False,auto_resource_monitoring=False)
assert Path('/proc/1/root/etc/hostname').read_text().strip()=='74b96c818a81'
root=Path('/proc/1/root/opt/rbf-full46-independent-CPU-20261021')
assert root.is_dir()
records=[];out=Path('/tmp/old-independent-reports.tar.gz')
with tarfile.open(out,'w:gz') as tar:
 for p in sorted(root.rglob('*.json')):
  if p.is_symlink():raise RuntimeError('symlink')
  b=p.read_bytes();assert len(b)<64*1024**2
  assert p.read_bytes()==b,'report changed during preservation'
  name=str(p.relative_to(root));info=tarfile.TarInfo(name);info.size=len(b);tar.addfile(info,io.BytesIO(b))
  records.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
assert any(r['name']=='verification/independent-full-factor-verification.json' for r in records)
with tarfile.open(out) as tar:
 for r in records:assert hashlib.sha256(tar.extractfile(r['name']).read()).hexdigest()==r['sha256']
T.upload_artifact('preserved-reports',artifact_object=out,wait_on_upload=True)
T.upload_artifact('preservation-manifest',dict(target='36eaa02cf66240819b4d9c85a605be73',files=records,archive_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),source_untouched=True,immutable_databases_retained_in_producer='03225babc6c34e45b56f202190ddfcb0'),wait_on_upload=True)
T.close()
