"""Read-only SDK snapshot/recheck. No SHA or numerical computation on the client.

Submission source bytes must be hashed against the external submission lock on
Linux. This snapshot is not a container terminal observation or authorization.
"""
from datetime import datetime, timezone

def status(task):
    value=task.status
    return getattr(value,'value',str(value))

def artifact_rows(task,task_id,bindings):
    assert type(bindings) is dict and bindings
    assert len(set(bindings.values()))==len(bindings)
    rows=[]
    for relative,key in sorted(bindings.items()):
        assert type(relative) is str and relative and type(key) is str and key
        artifact=task.artifacts[key]
        assert type(artifact.size) is int and artifact.size>=0
        assert type(artifact.hash) is str and len(artifact.hash)==64
        rows.append(dict(path=relative,bytes=artifact.size,sha256=artifact.hash,
            registered_artifact=dict(task_id=task_id,key=key,url=artifact.url,
                bytes=artifact.size,sha256=artifact.hash)))
    return rows

def snapshot(task,expected_task_id,sequence_id,bindings):
    task.reload()
    assert task.id==expected_task_id and status(task)=='completed'
    script=task.data.script
    assert script is not None and type(script.diff) is str and script.diff
    worker=task.data.last_worker
    assert type(worker) is str and worker
    return dict(kind='teacher_single_pass_live_ClearML_registration_snapshot_v1',
        task_id=task.id,sequence_id=sequence_id,task_status='completed',worker_id=worker,
        registration_snapshot_observed_at=datetime.now(timezone.utc).isoformat(),
        submission_script_text_for_remote_SHA=script.diff,
        submission_entry_point=script.entry_point,
        inventory=dict(kind='teacher_single_pass_registered_small_outputs_v1',
            task_id=task.id,sequence_id=sequence_id,files=artifact_rows(task,task.id,bindings)),
        container_terminal_identity_still_required=True,
        submission_source_remote_SHA_still_required=True,
        authorization_not_inferred=True,scientific_acceptance=False)

def recheck(task,before,bindings):
    after=snapshot(task,before['task_id'],before['sequence_id'],bindings)
    for key in ('task_id','sequence_id','task_status','worker_id',
                'submission_script_text_for_remote_SHA','submission_entry_point','inventory'):
        assert before[key]==after[key], 'platform registration/source changed: '+key
    return dict(kind='teacher_single_pass_live_registration_end_recheck_v1',
        task_id=after['task_id'],sequence_id=after['sequence_id'],
        start_observed_at=before['registration_snapshot_observed_at'],
        end_observed_at=after['registration_snapshot_observed_at'],
        all_selected_registration_and_script_fields_unchanged=True,
        saved_bytes_or_container_identity_not_inferred=True,scientific_acceptance=False)
