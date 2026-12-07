"""First local lossless storage preparation only; never numerical qualification."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PREPARATION = HERE / 'preparation.json'
ATTEMPT = HERE / 'attempt-once'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def main():
    prep = json.loads(PREPARATION.read_bytes())
    assert sha(Path(__file__)) == prep['entry_sha256']
    assert str(Path(sys.executable).absolute()) == prep['python']
    assert prep['seed'] == 1337 and prep['sequence'] == '0036'
    for item in prep['source_pins']:
        assert sha(item['path']) == item['sha256']
    proof = Path(prep['source_receipt']['path'])
    assert sha(proof) == prep['source_receipt']['sha256']
    source = json.loads(proof.read_bytes())
    assert source['actual_SSH_exit_code'] == 0
    assert source['registered_identity_before_and_after_passed'] is True
    assert source['result']['all_selected_original_member_SHA_reread'] is True
    assert source['contract']['source_task'] == prep['source_task']
    expected = {x['archive_member']: x for x in source['result']['files']
                if x['archive_member'].split('/')[-2] == prep['sequence']}
    assert len(expected) == 7
    original = {}
    for item in prep['original_files']:
        assert expected[item['archive_member']] == item
        path = Path(item['path'])
        assert path.is_file() and not any(x.is_symlink() for x in (path, *path.parents))
        assert path.stat().st_size == item['bytes']
        original[str(path)] = identity(path)
    raw = Path(prep['database']['path'])
    assert not any(Path(str(raw)+s).exists() for s in ('-wal', '-journal', '-shm'))
    assert shutil.disk_usage(HERE).free > 2*prep['max_storage_output_bytes']+prep['free_storage_reserve_bytes']
    ATTEMPT.mkdir(exist_ok=False)
    began = time.monotonic()
    save(ATTEMPT/'actual-start.json', dict(at=now(), PID=os.getpid(), entry_sha256=sha(Path(__file__)),
        scope='local_lossless_storage_only', source_original_stat_identities=original,
        output_root=str(ATTEMPT), numeric_execution=False, automatic_retry=False))
    def stage(name, args):
        save(ATTEMPT/(name+'-start.json'), dict(at=now(), args=list(map(str,args))))
        with (ATTEMPT/(name+'.stdout.log')).open('x') as out, (ATTEMPT/(name+'.stderr.log')).open('x') as err:
            result = subprocess.run(list(map(str,[sys.executable,'-B','-u',*args])), stdout=out, stderr=err)
        save(ATTEMPT/(name+'-exit.json'), dict(at=now(), exit_code=result.returncode))
        if result.returncode:
            raise RuntimeError(name+' failed; preserve outputs and do not retry automatically')
    try:
        for item in prep['original_files']:
            assert sha(item['path']) == item['sha256']
        save(ATTEMPT/'original7-source-full-SHA-readback.json', dict(at=now(), files=prep['original_files'], all7_SHA_equal=True))
        compact = ATTEMPT/'sequence0036.compact.sqlite'
        stage('lossless-compaction', [prep['compactor'], '--source', raw, '--source-sha256', prep['database']['sha256'],
            '--destination', compact, '--max-output-bytes', prep['max_storage_output_bytes'],
            '--min-free-bytes', prep['free_storage_reserve_bytes']])
        storage = compact.with_suffix('.sqlite.storage.json')
        stage('independent-original-storage-readback', [prep['independent_verifier'],
            '--source', raw, '--source-sha256', prep['database']['sha256'],
            '--compact', compact, '--compact-sha256', sha(compact),
            '--storage-receipt', storage, '--receipt-sha256', sha(storage),
            '--output', ATTEMPT/'independent-storage-readback.json'])
        checked = json.loads((ATTEMPT/'independent-storage-readback.json').read_bytes())
        assert checked['all_original_witness_bytes_independently_equal']
        assert checked['all_original_nonwitness_typed_tables_independently_equal']
        for pin in prep['source_pins']:
            assert sha(pin['path']) == pin['sha256']
        spec = importlib.util.spec_from_file_location('existing_lossless_sealer_only', prep['compactor'])
        codec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(codec)
        sealed = codec.seal_compressed(compact, ATTEMPT/'sequence0036.compact.sqlite.gz', sha(compact),
            max_output_bytes=prep['max_storage_output_bytes'], min_free_bytes=prep['free_storage_reserve_bytes'])
        save(ATTEMPT/'sealed-compact-full-byte-readback.json', sealed)
        for item in prep['original_files']:
            path = Path(item['path'])
            assert identity(path) == original[str(path)] and sha(path) == item['sha256']
        save(ATTEMPT/'source-bound-lossless-storage-complete.json', dict(at=now(), seed=1337, sequence='0036',
            source_task=prep['source_task'], original_database=prep['database'],
            compact_bytes=compact.stat().st_size, compact_sha256=sha(compact), sealed=sealed,
            independent_storage_receipt_sha256=sha(ATTEMPT/'independent-storage-readback.json'),
            elapsed_seconds=time.monotonic()-began, all_original7_files_preserved_and_SHA_unchanged=True,
            original_physical_database_byte_identity=False, storage_fidelity_only=True,
            numeric_execution=False, source_transfer=False, scientific_acceptance=False,
            full_teacher_accepted=False, full_A_K_complete=False))
        save(ATTEMPT/'actual-exit.json', dict(at=now(), exit_code=0))
    except BaseException as error:
        save(ATTEMPT/'failure.json', dict(at=now(), type=type(error).__name__, error=str(error),
            elapsed_seconds=time.monotonic()-began, partial_files_preserved=True, automatic_retry=False))
        save(ATTEMPT/'actual-exit.json', dict(at=now(), exit_code=1))
        raise


if __name__ == '__main__':
    main()
