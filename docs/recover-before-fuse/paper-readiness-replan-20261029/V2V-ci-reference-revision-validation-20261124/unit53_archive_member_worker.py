"""Compare the original and staged SQLite members in the two registered unit 53 archives."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory


def database_member(archive, database_name, preparation_name=None):
    names = set()
    database = None
    preparation = None
    with tarfile.open(archive, 'r|gz') as tar:
        for item in tar:
            relative = Path(item.name)
            assert not relative.is_absolute() and '..' not in relative.parts
            assert item.name not in names and (item.isdir() or item.isfile())
            names.add(item.name)
            if item.name == database_name:
                assert item.isfile() and item.size >= 16
                with tar.extractfile(item) as stream:
                    header = stream.read(16)
                    assert header == b'SQLite format 3\0'
                    h = hashlib.sha256(header)
                    size = len(header)
                    for block in iter(lambda: stream.read(1024**2), b''):
                        h.update(block)
                        size += len(block)
                    assert size == item.size
                database = dict(bytes=size, sha256=h.hexdigest())
            if preparation_name is not None and item.name == preparation_name:
                assert item.isfile() and 0 < item.size <= 65536
                with tar.extractfile(item) as stream:
                    raw = stream.read(item.size + 1)
                assert len(raw) == item.size
                preparation = dict(sha256=hashlib.sha256(raw).hexdigest(), document=json.loads(raw))
    assert database is not None and (preparation_name is None or preparation is not None)
    return database, preparation


def compare_registered(task, worker, inputs, work, download, get_task):
    archive_results = {}
    for label in ('original', 'staged'):
        item = inputs[label]
        pin = item['artifact']
        source = get_task(task_id=pin['task'])
        assert source.id == pin['task']
        with TemporaryDirectory(prefix=label+'-', dir=work) as tmp:
            path = Path(tmp) / 'registered.tar.gz'
            assert shutil.disk_usage(tmp).free >= pin['bytes'] + 16 * 1024**2
            download(source, pin['key'], pin, path)
            observed, preparation = database_member(path, item['member'], item.get('preparation_member'))
        archive_results[label] = dict(artifact=pin, member=item['member'], observed_database=observed)
        if preparation is not None:
            doc = preparation['document']
            assert preparation['sha256'] == item['preparation_sha256']
            assert doc['unit_index'] == 53
            assert doc['original_database'] == inputs['expected_database']
            assert doc['original_database_head']['committed_events'] == 68
            assert doc['event_id'] == inputs['event'] and doc['committed_history_sha256'] == inputs['preceding_history_sha256']
            archive_results[label]['preparation_sha256'] = preparation['sha256']
    matched = archive_results['original']['observed_database'] == archive_results['staged']['observed_database'] == inputs['expected_database']
    return dict(unit=53, task=task, worker=worker, source_trace_sha256=inputs['source_trace_sha256'],
                checkpoint_task=inputs['checkpoint_task'], event=inputs['event'],
                original=archive_results['original'], staged=archive_results['staged'],
                expected_database=inputs['expected_database'], database_bytes_match=matched,
                formal_acceptance=False)


def main():
    from clearml import Task
    if not __debug__ or sys.platform != 'linux':
        raise RuntimeError('The archive readback needs Linux and enabled verification assertions')
    task = Task.init()
    remote = Task.get_task(task_id=task.id)
    worker = remote.data.last_worker
    assert worker in WORKERS
    print('Reading unit 53 original and staged archives', worker, flush=True)
    with TemporaryDirectory(prefix='v2v-unit53-archive-member-') as temporary:
        work = Path(temporary)
        result = compare_registered(task.id, worker, INPUTS, work, checked_download, Task.get_task)
        receipt = work / 'unit53-original-and-staged-database.json'
        receipt.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n')
        assert task.upload_artifact('unit53-original-and-staged-database', receipt, wait_on_upload=True)
        task.flush(wait_for_uploads=True)
        assert result['database_bytes_match'], 'Original and staged database comparison differs from the registered checkpoint'
    print('Unit 53 verified both registered members', result['expected_database'], flush=True)
    task.mark_completed()


if __name__ == '__main__':
    main()

