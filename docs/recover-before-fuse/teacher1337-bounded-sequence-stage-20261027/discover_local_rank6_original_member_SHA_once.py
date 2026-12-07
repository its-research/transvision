"""Establish all35 member hashes from the already-preserved original rank6."""
from pathlib import Path
import datetime
import hashlib
import json
import os
from discover_registered_archive_member_SHA import discover

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = P/'rank6-local-original-member-SHA-discovery-20261028'
ARCHIVE = BASE/'teacher1337-original-rank-transport-20261027/rank6/replay-rank6.tar.gz'
EXPECTED_BYTES = 34284235654
EXPECTED_SHA = '129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def identity(path):
    assert path.is_file() and not any(q.is_symlink() for q in (path,*path.parents))
    s=path.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def main():
    from clearml import Task
    control=P/'registered-archive-member-SHA-discovery-local-controls-20261028.json'
    controls=json.loads(control.read_bytes())
    assert controls['checks_passed']==17
    for path,pin in controls['source_code_pins'].items():assert sha(path)==pin
    frozen=BASE/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
    assert sha(frozen)=='c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
    inventory=P.parent/'teacher-compact-storage-20261014/rank6-original-member-inventory.json'
    assert sha(inventory)=='19be205293913ed3b7a84212f33cf9807d1fa4a669dac3f328806247b640d4c4'
    old=json.loads(inventory.read_bytes())
    assert old['archive_bytes']==EXPECTED_BYTES and old['archive_sha256']==EXPECTED_SHA
    assert len(old['files'])==35 and old['members']==41
    historical=ARCHIVE.parent/'complete-readback.json'
    previous=json.loads(historical.read_bytes())
    assert previous['task_id']==TASK and previous['artifact']=='replay-rank6'
    assert previous['download_stream_SHA_and_full_local_reread_SHA_passed']
    assert previous['sha256']==EXPECTED_SHA and previous['bytes']==EXPECTED_BYTES
    before=identity(ARCHIVE)
    assert before[2]==EXPECTED_BYTES
    task=Task.get_task(task_id=TASK);task.reload();asset=task.artifacts['replay-rank6']
    assert str(task.status)=='completed' and asset.size==EXPECTED_BYTES and asset.hash==EXPECTED_SHA
    original_url=asset.url
    assert not OUT.exists()
    save(P/'rank6-local-original-member-SHA-discovery-once.json', {
        'at':datetime.datetime.now().astimezone().isoformat(),'PID':os.getpid(),
        'entry_sha256':sha(Path(__file__)),'source_archive':str(ARCHIVE),
        'archive_identity_before':before,'archive_bytes':EXPECTED_BYTES,
        'archive_sha256':EXPECTED_SHA,'output':str(OUT),'numeric_execution':False,
        'download_started':False,'source_deleted':False,'automatic_retry':False})
    OUT.mkdir()
    failure=None
    try:
        with ARCHIVE.open('rb') as f:
            assert identity(ARCHIVE)==before
            computed=discover(f,old,lambda row:print(json.dumps(row),flush=True))
        assert identity(ARCHIVE)==before
        save(OUT/'computed-inventory-before-platform-recheck.json',computed)
        task.reload();asset=task.artifacts['replay-rank6']
        assert str(task.status)=='completed' and asset.size==EXPECTED_BYTES and asset.hash==EXPECTED_SHA
        assert asset.url==original_url
        for path,pin in controls['source_code_pins'].items():assert sha(path)==pin
        assert sha(inventory)=='19be205293913ed3b7a84212f33cf9807d1fa4a669dac3f328806247b640d4c4'
        derived=dict(computed)
        derived.update(rank=6,source_task=TASK,
            whole_archive_registration_before_after_recheck_still_required=False,
            current_registered_artifact_size_SHA_before_after_passed=True,
            member_hashes_are_newly_computed_not_invented_historical_values=True)
        target=OUT/'rank6-original-complete-member-SHA-inventory.json'
        save(target,derived)
        save(OUT/'complete-member-SHA-provenance.json', {
            'at':datetime.datetime.now().astimezone().isoformat(),'source_task':TASK,'rank':6,
            'source_archive':str(ARCHIVE),'source_archive_bytes':EXPECTED_BYTES,
            'source_archive_SHA':EXPECTED_SHA,'archive_identity_before_and_after':before,
            'old_inventory':str(inventory),'old_inventory_SHA':sha(inventory),
            'historical_complete_archive_readback':str(historical),
            'historical_complete_archive_readback_SHA':sha(historical),
            'new_inventory':str(target),'new_inventory_SHA':sha(target),
            'complete_original_member_count':35,'complete_original_directory_count':6,
            'all5_original_sequences_and35_members_preserved':True,
            'current_platform_before_after_size_SHA_and_URL_unchanged':True,
            'source_code_pins':controls['source_code_pins'],
            'data_payload_files_extracted_or_rewritten':False,'new_download_started':False,
            'numeric_execution':False,'failed0010_numeric_not_retried':True,
            'teacher_modified':False,'source_deleted':False,
            'full46_accepted':False,'full_A_K_complete':False})
    except BaseException as error:
        failure={'type':type(error).__name__}
        raise
    finally:
        save(OUT/'discovery-pipeline-terminal.json', {
            'at':datetime.datetime.now().astimezone().isoformat(),'failure':failure,
            'numeric_execution':False,'new_download_started':False,
            'automatic_retry':False,'source_deleted':False})
    print(json.dumps({'rank6_original_member_SHA_established':35,'output':str(OUT),
        'new_download_started':False,'numeric_execution':False}))


if __name__=='__main__':main()
