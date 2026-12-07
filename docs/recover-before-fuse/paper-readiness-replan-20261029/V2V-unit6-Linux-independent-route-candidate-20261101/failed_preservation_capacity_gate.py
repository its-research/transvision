"""Capacity for original failed/stopped artifact readback only, no extraction."""
from pathlib import Path
import collection_storage_admission as storage
import admit_registered_collection_storage_once as admission

def plan_failed_preservation(rows,*,available_bytes,MemAvailable_bytes):
 assert rows and all(type(r['bytes']) is int and r['bytes']>=0 for r in rows.values())
 assert type(available_bytes) is int and type(MemAvailable_bytes) is int
 download=sum(r['bytes'] for r in rows.values());reserve=64*1024**2
 return dict(admitted=available_bytes>download+reserve and MemAvailable_bytes>download+8*1024**3,
     registered_artifact_bytes=download,metadata_log_reserve_bytes=reserve,
     available_bytes=available_bytes,MemAvailable_bytes=MemAvailable_bytes,
     extracted_bytes=0,original_failed_collector_does_not_extract_archives=True,
     numeric_or_model_execution=False,resource_caps_added=False)

def require_failed_preservation_capacity(task,root):
 root=Path(root);admission.require_tmpfs(root)
 rows=admission.snapshot(task);assert str(task.status) in ['failed','stopped']
 result=plan_failed_preservation(rows,**storage.current_resources(root))
 assert result['admitted'],'Hold: failed artifact preservation capacity insufficient'
 return dict(task_id=task.id,status=str(task.status),registered_artifacts=rows,capacity=result,
     original_collector_source_SHA256=admission.COLLECTOR_SHA,
     independent_numeric_acceptance=False,automatic_retry=False)
