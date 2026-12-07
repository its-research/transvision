"""Bind exact archive inspection and current tmpfs capacity to the actual task."""
from pathlib import Path
import json,hashlib
import collection_storage_admission as storage
import admit_registered_collection_storage_once as admission

def verify_proof_record(proof,*,task_id,artifacts):
 assert proof['task_id']==task_id and proof['registered_artifacts']==artifacts
 assert proof['original_frozen_seal_validation_passed'] is True
 assert proof['original_collector_source_SHA256']==admission.COLLECTOR_SHA
 assert proof['original_collector_not_executed'] is True
 assert proof['numeric_or_model_executed'] is False
 assert proof['source_payload_stored_or_deleted'] is False
 assert proof['automatic_retry'] is False
 assert proof['original_collection_per_member_SHA_still_required'] is True
 plan=proof['exact_full_archive_source_preinspection'];ar=artifacts['complete-unit-archive']
 assert plan['compressed_bytes']==ar['bytes'] and plan['compressed_sha256']==ar['sha256']
 assert plan['all_archive_member_sizes_observed'] is True
 assert plan['gzip_CRC_and_ISIZE_checked'] is True
 assert plan['payload_retained_or_extracted'] is False
 assert plan['per_member_numeric_or_SHA_acceptance_claimed'] is False
 assert plan['replay_file_count']==7 and type(plan['file_count']) is int and plan['file_count']>=7
 assert type(plan['all_materialized_member_bytes']) is int and plan['all_materialized_member_bytes']>0
 return plan

def require_current_capacity(task,root,proof_path,proof_sha256):
 root=Path(root);proof_path=Path(proof_path)
 assert proof_path.is_absolute() and proof_path.parent==root
 assert not proof_path.is_symlink()
 raw=proof_path.read_bytes();assert hashlib.sha256(raw).hexdigest()==proof_sha256
 proof=json.loads(raw);artifacts=admission.snapshot(task)
 assert str(task.status)=='completed'
 plan=verify_proof_record(proof,task_id=task.id,artifacts=artifacts)
 admission.require_tmpfs(root)
 current=storage.capacity(plan,artifacts,storage_kind='shared_memory',**storage.current_resources(root))
 assert current['admitted'] is True,'Hold: current exact collection capacity is insufficient'
 return current
