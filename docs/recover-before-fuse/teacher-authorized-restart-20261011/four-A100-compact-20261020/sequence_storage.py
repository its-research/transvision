"""Move only newly completed sequence evidence to verified remote archives.

The independent reader must consume the explicit per-sequence index. Legacy
four-rank archives are not claimed to contain the removed SQLite files.
The producer's unchanged upload_verified_archive verifies every remote byte.
"""
def preserve_completed_sequence(task, base, rank, sequence, destination):
    import fcntl
    import stat
    base = Path(base)
    destination = Path(destination)
    assert type(rank) is int and 0 <= rank < 4
    assert isinstance(sequence, str) and sequence.isdigit()
    assert destination == base / f'rank-{rank}' / sequence
    assert not any(p.is_symlink() for p in (destination, *destination.parents))
    assert destination.is_dir()
    assert not list(destination.rglob('*-journal'))
    assert not list(destination.rglob('*-wal'))
    assert not list(destination.rglob('*-shm'))
    key = f'replay-rank{rank}-sequence{sequence}'
    archive = base / (key + '.tar.gz')
    index = base / (key + '-storage.json')
    assert not archive.exists() and not index.exists(), 'never overwrite prior attempt evidence'

    def inventory():
        records = []
        directories = []
        for path in sorted(destination.rglob('*')):
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                directories.append(path)
            else:
                assert stat.S_ISREG(mode) and not path.is_symlink(), 'ordinary sequence files required'
                records.append({'path': str(path.relative_to(destination)),
                                'bytes': path.stat().st_size, 'sha256': sha(path)})
        assert records and any(r['path'].endswith('.sqlite') for r in records)
        return records, directories

    # Only one temporary archive/transfer at a time on this host task. Other
    # ranks retain their current completed sequence while waiting for this lock.
    with (base / '.sequence-storage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.monotonic()
        records, directories = inventory()
        print(json.dumps({'phase': 'teacher_sequence_storage_begin', 'rank': rank,
                          'sequence_id': sequence, 'raw_file_bytes': sum(r['bytes'] for r in records)}), flush=True)
        with tarfile.open(archive, 'x:gz', compresslevel=1) as output:
            output.add(destination, arcname=f'rank-{rank}/{sequence}')
        archive_sha, archive_bytes = sha(archive), archive.stat().st_size
        # Retain the source until upload, full remote readback, and the durable
        # readback receipt all succeed. Failure never reaches local cleanup.
        upload_verified_archive(task, key, archive)
        receipt_path = base / (key + '-byte-readback.json')
        receipt = json.loads(receipt_path.read_text())
        assert receipt['full_remote_byte_readback'] is True
        assert receipt['sha256'] == archive_sha and receipt['bytes'] == archive_bytes
        current, current_dirs = inventory()
        assert current == records and current_dirs == directories, 'sequence changed during preservation'
        record = {
            'kind': 'rbf_teacher_completed_sequence_remote_storage_v1',
            'task_id': task.id, 'rank': rank, 'sequence_id': sequence,
            'artifact': key, 'archive_sha256': archive_sha, 'archive_bytes': archive_bytes,
            'members': records, 'archive_member_root': f'rank-{rank}/{sequence}',
            'remote_full_byte_readback': True, 'local_source_release_authorized_by_readback': True,
            'scientific_acceptance': False,
        }
        write(index, record)
        task.upload_artifact(key + '-storage', artifact_object=index, wait_on_upload=True)
        # Delete only the exact inventoried new files. Unknown files, symlinks,
        # previous runs, and failed sequences cannot be selected by this helper.
        assert inventory() == (records, directories)
        for row in records:
            (destination / row['path']).unlink()
        for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
            directory.rmdir()
        destination.rmdir()
        print(json.dumps({'phase': 'teacher_sequence_storage_verified', 'rank': rank,
                          'sequence_id': sequence, 'archive_bytes': archive_bytes,
                          'archive_sha256': archive_sha, 'seconds': time.monotonic() - started,
                          'local_sequence_released': True, 'scientific_acceptance': False}), flush=True)
        return record
