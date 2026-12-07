"""Whole3090 read-only resource predicates, no environment/Task mutation.

The caller must independently acquire current SDK/proc/NVML observations and
verify the input archive inventory. Caller JSON alone is not resource evidence.
"""
import math
import time
import uuid

MANIFEST='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
WORKER='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
PEERS={WORKER,'10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7'}
RESERVE=454501766510
FULL_FREE=700*1024**3


def integer(value):
    assert type(value) is int and value>=0
    return value


def storage(rows, runtime_unpacked_bytes, already_verified_archives):
    """Original retained-output formula; no hypothetical cleanup credit."""
    assert 0<len(rows)<=45
    ids={row['sequence_id'] for row in rows}
    assert len(ids)==len(rows)
    assert set(already_verified_archives)<=ids
    assert type(runtime_unpacked_bytes) is int and runtime_unpacked_bytes>0
    retained=sum(sum(integer(member['bytes']) for member in row['storage']['members']) for row in rows)
    missing=sum(integer(row['archive_bytes']) for row in rows if row['sequence_id'] not in already_verified_archives)
    concurrent=sum(sorted([sum(integer(member['bytes']) for member in row['storage']['members'])
                           for row in rows],reverse=True)[:8])
    required=max(FULL_FREE,RESERVE+retained+missing+len(rows)*runtime_unpacked_bytes+2*1024**3)
    return dict(all_retained_sequence_bytes=retained,missing_archive_bytes=missing,
                eight_concurrent_input_peak_bytes=concurrent,
                all_retained_runtime_bytes=len(rows)*runtime_unpacked_bytes,
                reserved_shared_disk_bytes=RESERVE,required_free_bytes=required,
                hypothetical_cleanup_credit_bytes=0)


def validate(snapshot, authority, plan, *, manifest_sha256, closure_sha256,
             rows, runtime_unpacked_bytes, already_verified_archives):
    """Pure predicates only. A concrete source-locked bootstrap supplies evidence."""
    assert snapshot['kind']=='teacher_single_pass_live_whole_host_resource_observation_v1'
    assert authority['worker_id']==snapshot['worker_id']==WORKER
    assert type(authority['task_id']) is str and authority['task_id']==snapshot['task_id']
    assert authority['parallel_sequences']==8 and type(authority['parallel_sequences']) is int
    assert authority['manifest_sha256']==manifest_sha256==MANIFEST
    assert type(closure_sha256) is str and len(closure_sha256)==64
    assert all(value in '0123456789abcdef' for value in closure_sha256)
    assert authority['source_closure_sha256']==closure_sha256
    assert authority['semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert authority['factor_ATOL_RTOL']==[1e-4,1e-4]
    assert authority['automatic_retry'] is False
    assert authority['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    reference=authority['frozen_container_reference']
    assert reference.endswith('@'+IMAGE) and snapshot['configured_container_reference']==reference
    assert authority['physical_identity_basis']=='device_minor'
    expected=authority['expected_host_uuid_by_minor']
    assert set(expected)==set(str(i) for i in range(8))
    uuids=set(expected.values());assert len(uuids)==8
    assert all(type(value) is str and value.startswith('GPU-') for value in uuids)
    assert all(str(uuid.UUID(value[4:]))==value[4:] for value in uuids)
    # Container NVML ordinals need not equal host Device Minor; bind by UUID.
    assert set(snapshot['visible_index_UUIDs'])==set(str(i) for i in range(8))
    assert set(snapshot['visible_index_UUIDs'].values())==uuids
    assert snapshot['proc_device_minor_UUIDs']==expected
    assert len(snapshot['proc_device_minor_UUIDs'])==8
    assert snapshot['active_GPU_compute_UUIDs']==[]
    peers=snapshot['peer_workers']
    assert len(peers)==3 and {row['id'] for row in peers}==PEERS
    for row in peers:
        if row['id']==WORKER:assert row['task_id']==authority['task_id']
        else:assert row['task_id'] is None
    assert snapshot['machine_architecture']=='x86_64' and snapshot['numpy_version']=='1.26.4'
    affinity=snapshot['CPU_affinity']
    assert len(affinity)>=8 and len(affinity)==len(set(affinity))
    assert all(type(cpu) is int and cpu>=0 for cpu in affinity)
    assert integer(snapshot['available_RAM'])>=64*1024**3
    assert type(snapshot['work_filesystem_is_separate_from_root']) is bool
    assert snapshot['work_filesystem_is_separate_from_root'] is True
    assert snapshot['work_path_writable'] is True
    assert integer(snapshot['work_free_bytes'])>integer(plan['required_free_bytes'])>=FULL_FREE
    assert plan==storage(rows,runtime_unpacked_bytes,already_verified_archives)
    assert plan['reserved_shared_disk_bytes']==RESERVE
    assert plan['hypothetical_cleanup_credit_bytes']==0
    assert snapshot['resource_settings_modified_by_observer'] is False
    assert type(snapshot['observed_epoch']) in (int,float)
    assert math.isfinite(snapshot['observed_epoch']) and snapshot['observed_epoch']>0
    assert 0<=time.time()-snapshot['observed_epoch']<=30
    return dict(purpose='independent_teacher_single_pass_numeric',resource_admission_passed=True,
                container_image=IMAGE,input_manifest_sha256=MANIFEST,
                single_pass_source_closure_sha256=closure_sha256,
                CPU_affinity=affinity,reserved_shared_disk_bytes=RESERVE,
                parallel_sequences=8,worker=WORKER,physical_GPU_UUIDs=sorted(uuids),
                host_resource_observation=snapshot,storage_plan=plan,
                new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
                independent_observation_and_source_inventory_provenance_still_required=True,
                execution_authority_not_granted_by_this_predicate=True,
                full_teacher_scientific_acceptance=False)
