"""Read existing local rank0/rank1 once; write only member SHA evidence.

No payload extraction, remote input transfer, numerical computation or task mutation.
The original tested stream verifier checks every member and the entire gzip SHA.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
SOURCE = DOCS / 'teacher1337-bounded-sequence-stage-20261027'
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = HERE / 'local-rank01-member-readback'
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
COHORT = SOURCE / 'original46-complete-member-SHA-inventory-cohort-20261028.json'
COHORT_SHA = 'e1091af4dc210859cf6c17d76e854b2a065d98771197ec5fdeb3edf4e2d32960'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def identity(path):
    assert path.is_file() and not any(p.is_symlink() for p in [path, *path.parents])
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def main():
    from clearml import Task
    assert not sys.flags.optimize
    assert not OUT.exists(), 'Inspect the same attempt; never restart automatically'
    control_path = SOURCE / 'registered-archive-member-SHA-discovery-local-controls-20261028.json'
    controls = json.loads(control_path.read_bytes())
    assert controls['checks_passed'] == 17
    for path, pin in controls['source_code_pins'].items():
        assert sha(path) == pin
    assert sha(COHORT) == COHORT_SHA
    cohort = json.loads(COHORT.read_bytes())
    assert cohort['source_task'] == TASK
    assert sha(cohort['frozen_source_index']) == cohort['frozen_source_index_SHA']
    assert shutil.disk_usage(BASE).free > 1024**3
    sys.path.insert(0, str(SOURCE))
    from discover_registered_archive_member_SHA import contract, discover
    sources = []
    task = Task.get_task(task_id=TASK)
    task.reload()
    assert str(task.status) == 'completed'
    for rank in (0, 1):
        row = next(r for r in cohort['rank_matrix'] if r['rank'] == rank)
        inventory = Path(row['source_inventory'])
        assert sha(inventory) == row['source_inventory_sha256']
        data = json.loads(inventory.read_bytes())
        contract(data)
        assert len(data['files']) == 42 and all('sha256' in r for r in data['files'])
        key = f'replay-rank{rank}'
        archive = BASE / f'teacher1337-original-rank-transport-20261027/rank{rank}/{key}.tar.gz'
        receipt = archive.parent / 'complete-readback.json'
        received = json.loads(receipt.read_bytes())
        assert received['task_id'] == TASK and received['artifact'] == key
        assert received['download_stream_SHA_and_full_local_reread_SHA_passed']
        assert received['bytes'] == data['archive_bytes']
        assert received['sha256'] == data['archive_sha256']
        asset = task.artifacts[key]
        assert asset.size == data['archive_bytes'] and asset.hash == data['archive_sha256']
        before = identity(archive)
        assert before[2] == data['archive_bytes']
        sources.append(dict(rank=rank, key=key, archive=str(archive), identity=before,
                            inventory=str(inventory), inventory_SHA=sha(inventory),
                            transport_receipt=str(receipt), transport_receipt_SHA=sha(receipt),
                            registered_url=asset.url, sequences=row['sequences'], data=data))
    OUT.mkdir()
    save(OUT / 'started.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
         pid=os.getpid(), entry_SHA=sha(__file__), cohort_SHA=COHORT_SHA,
         sources=sources, automatic_retry=False, payload_extraction=False,
         numeric_execution=False, new_transfer=False, source_deleted=False))
    results = []
    failure = None
    try:
        with (OUT / 'progress.jsonl').open('x') as log:
            for item in sources:
                rank = item['rank']
                directory = OUT / f'rank{rank}'
                directory.mkdir()
                started = time.monotonic()
                save(directory / 'started.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
                     pid=os.getpid(), rank=rank, archive=item['archive'], automatic_retry=False))

                def progress(row):
                    record = dict(at=datetime.datetime.now().astimezone().isoformat(), rank=rank, **row)
                    line = json.dumps(record, allow_nan=False)
                    log.write(line + '\n')
                    log.flush()
                    print(line, flush=True)

                archive = Path(item['archive'])
                assert identity(archive) == item['identity']
                with archive.open('rb') as stream:
                    result = discover(stream, item['data'], progress)
                assert identity(archive) == item['identity']
                assert sha(item['inventory']) == item['inventory_SHA']
                save(directory / 'computed-before-registration-recheck.json', result)
                task.reload()
                asset = task.artifacts[item['key']]
                assert str(task.status) == 'completed'
                assert asset.size == result['archive_bytes'] and asset.hash == result['archive_sha256']
                assert asset.url == item['registered_url']
                for path, pin in controls['source_code_pins'].items():
                    assert sha(path) == pin
                assert sha(COHORT) == COHORT_SHA
                result.update(rank=rank, sequences=item['sequences'], source_task=TASK,
                              completed_at=datetime.datetime.now().astimezone().isoformat(),
                              current_registered_artifact_size_SHA_before_after_passed=True,
                              whole_archive_registration_before_after_recheck_still_required=False,
                              complete_stream_and_member_readback_passed=True,
                              input_inventory_SHA=item['inventory_SHA'],
                              original_archive_stat_identity_before_after=item['identity'],
                              member_hashes_all_equal_original_inventory=True,
                              full_wall_seconds=time.monotonic()-started)
                save(directory / 'complete-member-readback.json', result)
                results.append(dict(rank=rank, receipt=str(directory / 'complete-member-readback.json'),
                                    receipt_SHA=sha(directory / 'complete-member-readback.json')))
    except BaseException as exc:
        failure = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        save(OUT / 'terminal.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
             status='completed' if failure is None else 'failed', failure=failure, results=results,
             source_member_coverage_sequences=12 if failure is None else None,
             full46_numeric_accepted=False, numeric_execution=False,
             payload_extraction=False, new_transfer=False, source_deleted=False,
             automatic_retry=False, existing_tasks_modified=False))


if __name__ == '__main__':
    main()
