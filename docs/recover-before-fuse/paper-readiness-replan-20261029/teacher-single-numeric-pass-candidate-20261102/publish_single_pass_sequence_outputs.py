"""Linux synchronous original-file uploader for an admitted outer Task.

No Task creation, status changes, retries or execution authorization on import.
The outer source-locked bootstrap owns publication authorization and child proof.
Registered hashes are checked here; a separate collector must read back bytes.
"""
import hashlib
import json
from pathlib import Path
import sys

WORKER='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
FILES='http://10.100.34.118:8081/'
REQUIRED={'single-pass-independent-targets.json','execution.json',
 'single-pass-evidence/candidate-report.json','single-pass-evidence/candidate-requests.bin',
 'single-pass-evidence/candidate-results.bin','single-pass-evidence/single-pass-protocol.json',
 'child-start.json','process.json','child.log','resource-admission.json','source-lock.json'}

def pin(path):
    path=Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    before=path.stat();assert 0<=before.st_size<=32*1024**2
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024**2),b''):h.update(block)
    after=path.stat()
    fields=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert fields(before)==fields(after)
    return dict(source_path=str(path),bytes=after.st_size,sha256=h.hexdigest())

def identity(task,expected):
    task.reload()
    assert task.id==expected['task_id'] and type(task.id) is str and task.id
    assert getattr(task.status,'value',str(task.status))=='in_progress'
    assert task.data.last_worker==expected['worker_id']==WORKER
    destination=getattr(task,'output_uri',None)
    assert type(destination) is str
    assert destination==FILES.rstrip('/') or destination.startswith(FILES), 'unapproved output destination before upload'

def publish(task,inventory,expected,attempt):
    assert sys.platform=='linux' and not sys.flags.optimize
    assert expected['concrete_outer_publication_authority_verified'] is True
    assert inventory['kind']=='teacher_single_pass_original_file_publication_inventory_v1'
    assert inventory['upload_performed'] is False
    sid=inventory['sequence_id']
    assert type(sid) is str and len(sid)==4 and sid.isascii() and sid.isdigit()
    rows=inventory['files'];assert len(rows)==11 and {r['path'] for r in rows}==REQUIRED
    assert len({r['source_path'] for r in rows})==len({r['artifact_key'] for r in rows})==11
    assert sum(r['bytes'] for r in rows)<=128*1024**2
    for row in rows:
        assert row['artifact_key']=='single-pass-'+sid+'-'+row['path'].replace('/','--')
        assert pin(row['source_path'])=={k:row[k] for k in ('source_path','bytes','sha256')}
    root=Path(attempt).absolute()
    assert root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
    identity(task,expected)
    assert not {r['artifact_key'] for r in rows}.intersection(task.artifacts)
    # Reserve before the first external write. Failure never retries this slot.
    with (root/'publication-request.json').open('x') as handle:
        json.dump(dict(task_id=task.id,sequence_id=sid,automatic_retry=False),handle)
    registered=[]
    try:
        for row in rows:
            identity(task,expected)
            assert row['artifact_key'] not in task.artifacts
            assert pin(row['source_path'])=={k:row[k] for k in ('source_path','bytes','sha256')}
            assert task.upload_artifact(row['artifact_key'],artifact_object=row['source_path'],wait_on_upload=True) is True
            identity(task,expected)
            value=task.artifacts[row['artifact_key']]
            assert value.size==row['bytes'] and value.hash==row['sha256']
            assert type(value.url) is str and value.url.startswith(FILES)
            registered.append(dict(path=row['path'],key=row['artifact_key'],url=value.url,
                                   bytes=value.size,sha256=value.hash))
        for row in rows:
            assert pin(row['source_path'])=={k:row[k] for k in ('source_path','bytes','sha256')}
        identity(task,expected)
        for row in registered:
            value=task.artifacts[row['key']]
            assert (value.url,value.size,value.hash)==(row['url'],row['bytes'],row['sha256'])
    except BaseException as error:
        with (root/'publication-failure.json').open('x') as handle:
            json.dump(dict(failure_type=type(error).__name__,registered=registered,
                           automatic_retry=False,partial_outputs_preserved=True),handle)
        raise
    result=dict(kind='teacher_single_pass_synchronous_registered_outputs_v1',
        task_id=task.id,worker_id=WORKER,sequence_id=sid,registered=registered,
        registered_metadata_matches_original_bytes=True,automatic_retry=False,
        original_files_copied_or_rewritten=False,whole_Task_completed=False,
        independent_download_and_saved_SHA_required=True,scientific_acceptance=False)
    with (root/'publication-registered.json').open('x') as handle:
        json.dump(result,handle,indent=2)
    return result
