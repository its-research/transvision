"""Disk-only preservation admission for failed registered outputs; no extraction."""
from pathlib import Path
from disk_collection_capacity_gate import source_bindings,observed_disk,storage,admission

def require_failed_disk_preservation_capacity(task,root):
 source_bindings();root=Path(root)
 assert root.is_absolute() and root.is_relative_to(admission.B)
 before=observed_disk(root)
 rows=admission.snapshot(task);assert str(task.status) in ['failed','stopped']
 assert rows and all(type(r['bytes']) is int and r['bytes']>=0 for r in rows.values())
 # The original disk capacity branch is used unchanged and conservatively
 # reserves its full normal input/log margin even though no extraction occurs.
 result=storage.capacity(dict(all_materialized_member_bytes=0),rows,storage_kind='disk',
                         available_bytes=before['available_bytes'],MemAvailable_bytes=before['MemAvailable_bytes'])
 assert result['admitted'],'Hold: registered failed outputs do not fit the actual backing disk'
 assert admission.snapshot(task)==rows and str(task.status) in ['failed','stopped']
 after=observed_disk(root);assert all(before[k]==after[k] for k in ['root','device','inode','mount'])
 result=storage.capacity(dict(all_materialized_member_bytes=0),rows,storage_kind='disk',
                         available_bytes=after['available_bytes'],MemAvailable_bytes=after['MemAvailable_bytes'])
 assert result['admitted']
 return dict(task_id=task.id,status=str(task.status),registered_artifacts=rows,
             capacity=result,storage_kind='disk',observation=after,extraction_performed=False,
             original_collector_source_SHA256=admission.COLLECTOR_SHA,
             independent_numeric_acceptance=False,automatic_retry=False)
