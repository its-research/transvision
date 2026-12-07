"""Storage-only first conversion of accepted original0078/0087; preserve sources."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
CASES = {
    '0078': (5, 'a9a33da9c4db51c6d4ccab75bae92bb1adfe7dc13c5d6cf90bc8fceff0511fe9'),
    '0087': (3, '37149abf9b0a1294f866283564debef93439816cce9b8beba9edd8a29179dfb4'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for raw in iter(lambda:f.read(4*1024**2), b''):
            h.update(raw)
    return h.hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence',choices=tuple(CASES),required=True)
    args = ap.parse_args()
    sid = args.sequence
    rank, source_receipt_sha = CASES[sid]
    out = BASE/f'teacher1337-original{sid}-source-bound-lossless-storage-20261028T0752'
    index = P/'teacher1337-original-six-case-partial-source-aware-index-20261028.json'
    assert sha(index) == 'b7779c426b18a09cf2e3c3e6d8b95290bb43c4098bd234d06419544c4dded87f'
    accepted = json.loads(index.read_bytes())
    case = next(c for c in accepted['cases'] if c['sequence']==sid)
    assert case['seed']==1337 and case['source_format']=='original raw SQLite'
    assert case['original_six_checks_and_postconditions_passed']
    assert sha(case['report'])==case['report_SHA'] and sha(case['audit'])==case['audit_SHA']
    report = json.loads(Path(case['report']).read_bytes())
    audit = json.loads(Path(case['audit']).read_bytes())
    assert report['source_task']==audit['source_task']==accepted['source_task']
    assert report['sequence_id']==audit['sequence']==sid and audit['actual_container_exit_code']==0
    assert report['unchanged_six_oracles_complete']
    assert audit['all_original_frozen_per_case_result_postconditions_rechecked']
    source_receipt = BASE/f'teacher1337-original-raw-two-sequence-readback-20261028T0150/sequence{sid}/sequence{sid}-original-source-ready.json'
    assert sha(source_receipt)==source_receipt_sha
    receipt = json.loads(source_receipt.read_bytes())
    assert receipt['source_task']==accepted['source_task'] and receipt['sequence']==sid and receipt['rank']==rank
    assert receipt['actual_SSH_transfer_exit_code']==0
    assert receipt['complete_original_archive_stream_SHA_passed']
    assert receipt['all42_original_file_member_SHA_passed'] and receipt['all7_original_directory_members_checked']
    inventory = P.parent/f'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-{rank}.json'
    inv = json.loads(inventory.read_bytes())
    assert inv['archive_sha256']==receipt['registered_archive_SHA_before_and_after']
    assert inv['archive_bytes']==receipt['registered_archive_bytes_before_and_after']
    expected = {r['name']:r for r in inv['files'] if r['name'].startswith(f'rank-{rank}/{sid}/')}
    rows = receipt['all7_selected_files_external_full_SHA_readback']
    assert len(expected)==len(rows)==7 and len({r['archive_member'] for r in rows})==7
    helper = P/'complete_original0037_source_then_storage_once.py'
    assert sha(helper)=='619badeecea46b62405fe01641b280b0be63e09e314f9b227462e796a904975e'
    spec = importlib.util.spec_from_file_location('frozen_original_storage_stages',helper)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.bindings()
    for row in rows:
        f = m.ordinary(Path(row['path']))
        original = expected[row['archive_member']]
        assert f.stat().st_size==row['bytes']==original['bytes']
        assert sha(f)==row['sha256']==original['sha256']
    raw = Path(next(r['path'] for r in rows if r['archive_member'].endswith('/sequence-0.sqlite')))
    raw_sha = case['original_database_SHA']
    assert sha(raw)==raw_sha==case['physical_database_SHA']
    assert not out.exists() and not any(q.is_symlink() for q in (out,*out.parents))
    assert shutil.disk_usage(out.parent).free>2*m.CAP+m.RESERVE
    save(P/f'complete-original{sid}-lossless-storage-once.json', {
        'at':datetime.datetime.now().astimezone().isoformat(),'PID':os.getpid(),
        'entry_sha256':sha(Path(__file__)),'sequence':sid,'source_index_sha256':sha(index),
        'source_receipt_sha256':source_receipt_sha,'output':str(out),
        'numeric_execution':False,'automatic_retry':False})
    out.mkdir()
    m.OUT = out
    save(out/'original7-source-qualification.json', {
        'receipt':str(source_receipt),'receipt_sha256':source_receipt_sha,
        'source_files':rows,'all_original7_SHA_reread':True,'numeric_execution':False})
    failure = None
    try:
        compact = out/f'sequence{sid}.compact.sqlite'
        m.stage('original-lossless-compaction',[m.W/'tools/event_track_v2x/compact_teacher_database.py',
            '--source',raw,'--source-sha256',raw_sha,'--destination',compact,
            '--max-output-bytes',m.CAP,'--min-free-bytes',m.RESERVE])
        storage = compact.with_suffix('.sqlite.storage.json')
        independent = out/'independent-storage-readback.json'
        m.stage('independent-original-storage-readback',[P/'verify_original_compact_pair_storage.py',
            '--source',raw,'--source-sha256',raw_sha,'--compact',compact,
            '--compact-sha256',sha(compact),'--storage-receipt',storage,
            '--receipt-sha256',sha(storage),'--output',independent])
        checked = json.loads(independent.read_bytes())
        assert checked['all_original_witness_bytes_independently_equal']
        assert checked['all_original_nonwitness_typed_tables_independently_equal']
        m.bindings()
        spec = importlib.util.spec_from_file_location('original_lossless_sealer',m.W/'tools/event_track_v2x/compact_teacher_database.py')
        codec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(codec)
        seal = codec.seal_compressed(compact,out/f'sequence{sid}.compact.sqlite.gz',sha(compact),
            max_output_bytes=m.CAP,min_free_bytes=m.RESERVE)
        save(out/'sealed-compact-full-byte-readback.json',seal)
        for row in rows:
            assert sha(row['path'])==row['sha256']
        save(out/'source-bound-lossless-storage-complete.json', {
            'at':datetime.datetime.now().astimezone().isoformat(),'sequence':sid,'seed':1337,
            'source_task':accepted['source_task'],'raw_SQLite_sha256':raw_sha,
            'raw_SQLite_bytes':raw.stat().st_size,'compact_SQLite_sha256':sha(compact),
            'compact_SQLite_bytes':compact.stat().st_size,'storage_receipt_sha256':sha(storage),
            'independent_storage_proof_sha256':sha(independent),'sealed':seal,
            'witnesses':checked['witnesses'],'all_original7_SHA_reread_after_completion':True,
            'all_original_schema_noninternal_tables_and_witness_bytes_verified':True,
            'source_and_all_intermediate_files_preserved':True,'numeric_execution':False,
            'compact_copy_numeric_acceptance_inherited':False,'teacher_modified':False,
            'full46_accepted':False,'full_A_K_complete':False})
    except BaseException as error:
        failure = {'type':type(error).__name__,'reason':str(error)}
        raise
    finally:
        save(out/'storage-pipeline-terminal.json', {
            'at':datetime.datetime.now().astimezone().isoformat(),'failure':failure,
            'automatic_retry':False,'source_deleted':False,'numeric_execution':False})


if __name__=='__main__':
    main()
