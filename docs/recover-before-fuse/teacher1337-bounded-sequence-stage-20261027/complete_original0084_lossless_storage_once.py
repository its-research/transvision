"""Preserve accepted0084 original bytes and create an independently checked copy."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import shutil
import sys

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = BASE/'teacher1337-original0084-source-bound-lossless-storage-20261028T0742'
SOURCE_PROOF = P/'original0084-independent-terminal-and-original7-final-readback-20261028.json'
RECEIPT = BASE/'teacher1337-original0084-first-numeric-after-source-20261028T0513/collection/sequence0084-original-source-ready.json'
RAW_SHA = 'c4add74b3299bc583dbeaaac477394bd5a23a7f6b6257d79a879155dc9c8da39'
CAP = 8*1024**3
RESERVE = 120*1024**3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for raw in iter(lambda:f.read(4*1024**2), b''):
            h.update(raw)
    return h.hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def main():
    helper = P/'complete_original0037_source_then_storage_once.py'
    # Reuse storage stages only. Never call the0037 main/source waiter.
    helper_sha = sha(helper)
    assert helper_sha == '619badeecea46b62405fe01641b280b0be63e09e314f9b227462e796a904975e'
    spec = importlib.util.spec_from_file_location('unchanged_source_storage_stages', helper)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.bindings()
    proof = json.loads(SOURCE_PROOF.read_bytes())
    receipt = json.loads(RECEIPT.read_bytes())
    assert sha(RECEIPT) == '8a0b2a22bbc5cd8bf065d1fdd9cdc257a769b0a864756ef4ef0c6f498c1dd487'
    assert proof['sequence'] == receipt['sequence'] == '0084'
    assert proof['source_task'] == receipt['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert proof['actual_pipeline_tool_exit0_observed']
    assert proof['actual_auditor_tool_exit0_observed']
    assert proof['all_scoped_original_six_oracles_and_postconditions_passed']
    assert sha(proof['report']) == proof['report_sha256']
    assert sha(proof['audit']) == proof['audit_sha256']
    assert receipt['actual_SSH_transfer_exit_code'] == 0
    assert receipt['complete_original_archive_stream_SHA_passed']
    assert receipt['all42_original_file_member_SHA_passed']
    assert receipt['all7_original_directory_members_checked']
    inventory = P.parent/'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-2.json'
    inv = json.loads(inventory.read_bytes())
    assert inv['archive_bytes'] == receipt['registered_archive_bytes_before_and_after']
    assert inv['archive_sha256'] == receipt['registered_archive_SHA_before_and_after']
    expected = {r['name']:r for r in inv['files'] if r['name'].startswith('rank-2/0084/')}
    rows = receipt['all7_selected_files_external_full_SHA_readback']
    assert len(expected) == len(rows) == 7
    seen = set()
    for row in rows:
        name = row['archive_member']
        assert name in expected and name not in seen
        f = m.ordinary(Path(row['path']))
        assert f.stat().st_size == row['bytes'] == expected[name]['bytes']
        assert sha(f) == row['sha256'] == expected[name]['sha256']
        seen.add(name)
    raw = Path(next(r['path'] for r in rows if r['archive_member'].endswith('/sequence-0.sqlite')))
    assert sha(raw) == RAW_SHA
    assert not OUT.exists() and not any(q.is_symlink() for q in (OUT,*OUT.parents))
    assert shutil.disk_usage(OUT.parent).free > 2*CAP+RESERVE
    save(P/'complete-original0084-lossless-storage-once.json', {
        'at':datetime.datetime.now().astimezone().isoformat(), 'PID':__import__('os').getpid(),
        'entry_sha256':sha(Path(__file__)), 'storage_stage_helper_sha256':helper_sha,
        'source_receipt_sha256':sha(RECEIPT), 'root_source_proof_sha256':sha(SOURCE_PROOF),
        'output':str(OUT), 'numeric_execution':False, 'automatic_retry':False})
    OUT.mkdir()
    m.OUT = OUT
    save(OUT/'original7-source-qualification.json', {
        'receipt':str(RECEIPT), 'receipt_sha256':sha(RECEIPT),
        'all_original7_SHA_reread':True, 'source_files':rows,
        'raw_source_sha256':RAW_SHA, 'numeric_execution':False})
    failure = None
    try:
        compact = OUT/'sequence0084.compact.sqlite'
        m.stage('original-lossless-compaction', [m.W/'tools/event_track_v2x/compact_teacher_database.py',
            '--source',raw,'--source-sha256',RAW_SHA,'--destination',compact,
            '--max-output-bytes',CAP,'--min-free-bytes',RESERVE])
        storage = compact.with_suffix('.sqlite.storage.json')
        independent = OUT/'independent-storage-readback.json'
        m.stage('independent-original-storage-readback', [P/'verify_original_compact_pair_storage.py',
            '--source',raw,'--source-sha256',RAW_SHA,'--compact',compact,
            '--compact-sha256',sha(compact),'--storage-receipt',storage,
            '--receipt-sha256',sha(storage),'--output',independent])
        checked = json.loads(independent.read_bytes())
        assert checked['all_original_witness_bytes_independently_equal']
        assert checked['all_original_nonwitness_typed_tables_independently_equal']
        m.bindings()
        spec = importlib.util.spec_from_file_location('frozen0084_lossless_sealer',m.W/'tools/event_track_v2x/compact_teacher_database.py')
        codec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(codec)
        seal = codec.seal_compressed(compact,OUT/'sequence0084.compact.sqlite.gz',sha(compact),
            max_output_bytes=CAP,min_free_bytes=RESERVE)
        save(OUT/'sealed-compact-full-byte-readback.json',seal)
        assert sha(raw) == RAW_SHA
        save(OUT/'source-bound-lossless-storage-complete.json', {
            'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0084','seed':1337,
            'source_task':receipt['source_task'],'raw_SQLite_sha256':RAW_SHA,
            'raw_SQLite_bytes':raw.stat().st_size,'compact_SQLite_sha256':sha(compact),
            'compact_SQLite_bytes':compact.stat().st_size,'storage_receipt_sha256':sha(storage),
            'independent_storage_proof_sha256':sha(independent),'sealed':seal,
            'original_physical_database_byte_identity':False,
            'all_original_schema_noninternal_tables_and_witness_bytes_verified':True,
            'source_and_all_intermediate_files_preserved':True,'numeric_execution':False,
            'compact_copy_numeric_acceptance_inherited':False,'teacher_modified':False,
            'full46_accepted':False,'full_A_K_complete':False})
    except BaseException as error:
        failure = {'type':type(error).__name__,'reason':str(error)}
        raise
    finally:
        save(OUT/'storage-pipeline-terminal.json', {
            'at':datetime.datetime.now().astimezone().isoformat(),'failure':failure,
            'automatic_retry':False,'source_deleted':False,'numeric_execution':False})


if __name__ == '__main__':
    main()
