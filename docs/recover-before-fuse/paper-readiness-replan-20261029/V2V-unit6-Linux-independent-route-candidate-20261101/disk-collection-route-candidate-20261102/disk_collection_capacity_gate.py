"""Disk-route candidate. Reuse exact registered archive proof and original disk formula.
No Task submission, payload transfer, numerical execution, deletion, or resource caps.
"""
from pathlib import Path
import hashlib,json,sys
P=Path(__file__).resolve().parent.parent
if str(P) not in sys.path:sys.path.insert(0,str(P))
import collection_capacity_proof_gate as original_gate
import collection_storage_admission as storage
import admit_registered_collection_storage_once as admission
PINS={'collection_capacity_proof_gate.py':'a157c986fdf1feb07ec6d5b08bc0c119e042f59bb8ab84bc549769b0959a4179','collection_storage_admission.py':'85f76f6bb1d5d6fd2353be4a2e5c7e1d3baaacfcc0ee763003af2898d10dd261','admit_registered_collection_storage_once.py':'4a07707505f069d196fa6b994b796e3c50a53f00cf3174b03780c976df04575f'}
ALLOWED_NATIVE_FILESYSTEMS={'ext4','xfs','btrfs','zfs'}
def source_bindings():
 assert sys.platform=='linux' and not sys.flags.optimize
 for name,pin in PINS.items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==pin,name

def containing_mount(root,mountinfo):
 root=Path(root)
 assert root.is_absolute() and '..' not in root.parts
 rows=[]
 for line in mountinfo.splitlines():
  before,after=line.split(' - ',1);a=before.split();b=after.split()
  # Ambiguous escape representation is held, never decoded into a new path.
  if '\\' in a[4]:continue
  mount=Path(a[4])
  if root.is_relative_to(mount):rows.append((len(mount.parts),mount,a,b))
 assert rows,'No exact containing mount'
 _,mount,a,b=max(rows,key=lambda x:x[0])
 assert b[0] in ALLOWED_NATIVE_FILESYSTEMS,'Hold: tmpfs/overlay/network/unknown backing disk not admitted'
 assert 'rw' in a[5].split(',') and 'ro' not in a[5].split(',')
 return dict(mountpoint=str(mount),filesystem=b[0],source=b[1],mount_id=a[0],major_minor=a[2],mount_root=a[3],options=a[5])

def observed_disk(root):
 root=Path(root)
 assert root.exists() and root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
 mount=containing_mount(root,Path('/proc/self/mountinfo').read_text())
 stat=root.stat()
 return dict(root=str(root),device=stat.st_dev,inode=stat.st_ino,mount=mount,
             **storage.current_resources(root))

def require_current_disk_capacity(task,root,proof_path,proof_sha256):
 source_bindings();root=Path(root);proof_path=Path(proof_path)
 assert root.is_absolute() and root.is_relative_to(admission.B)
 assert proof_path.is_absolute() and proof_path.parent==root and not proof_path.is_symlink()
 before=observed_disk(root)
 raw=proof_path.read_bytes();assert hashlib.sha256(raw).hexdigest()==proof_sha256
 proof=json.loads(raw);artifacts=admission.snapshot(task)
 assert str(task.status)=='completed'
 plan=original_gate.verify_proof_record(proof,task_id=task.id,artifacts=artifacts)
 result=storage.capacity(plan,artifacts,storage_kind='disk',
                         available_bytes=before['available_bytes'],MemAvailable_bytes=before['MemAvailable_bytes'])
 assert result['admitted'],'Hold: actual complete registered+expanded bytes exceed current disk capacity'
 after=observed_disk(root)
 assert all(before[k]==after[k] for k in ['root','device','inode','mount'])
 assert admission.snapshot(task)==artifacts and str(task.status)=='completed'
 result=storage.capacity(plan,artifacts,storage_kind='disk',
                         available_bytes=after['available_bytes'],MemAvailable_bytes=after['MemAvailable_bytes'])
 assert result['admitted']
 return dict(task_id=task.id,original_exact_archive_and_seal_proof_SHA256=proof_sha256,
             storage_kind='disk',observation=after,capacity=result,
             numerical_or_model_execution=False,original_numerical_sources_changed=False,
             artifact_server_originals_remain_required=True,full_route_qualified=False,
             task_completed_is_not_scientific_acceptance=True)
