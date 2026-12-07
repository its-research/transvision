"""Final independent byte readback after a real storage-pipeline tool exit0."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import zlib

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'


def ordinary(path):
    path = Path(path)
    assert path.is_absolute() and path.is_relative_to(BASE) and path.is_file()
    assert not any(p.is_symlink() for p in (path,*path.parents))
    return path


def sha(path):
    h = hashlib.sha256()
    with ordinary(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(ordinary(path).read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--observed-tool-exit',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a = ap.parse_args()
    assert a.output.is_absolute() and a.output.is_relative_to(P)
    assert not a.output.exists() and not any(p.is_symlink() for p in (a.output,*a.output.parents))
    observed = read(a.observed_tool_exit)
    assert observed['observed_exit_code']==0 and observed['stage']=='whole_lossless_storage_pipeline'
    assert observed['output_directory']==str(a.directory)
    terminal = a.directory/'storage-pipeline-terminal.json'
    assert read(terminal)['failure'] is None
    result = a.directory/'source-bound-lossless-storage-complete.json'
    v = read(result)
    sid = v['sequence']
    assert sid.isdigit() and len(sid)==4 and v['seed']==1337 and v['source_task']==TASK
    assert v['numeric_execution'] is False and v['compact_copy_numeric_acceptance_inherited'] is False
    for label in ('original-lossless-compaction','independent-original-storage-readback'):
        assert read(a.directory/(label+'-observed-exit.json'))['observed_exit_code']==0
    qualification = read(a.directory/'original7-source-qualification.json')
    receipt_path = Path(qualification['receipt'])
    assert sha(receipt_path)==qualification['receipt_sha256']
    receipt = read(receipt_path)
    assert receipt['source_task']==TASK and receipt['sequence']==sid
    assert receipt['actual_SSH_transfer_exit_code']==0
    assert receipt['complete_original_archive_stream_SHA_passed']
    assert receipt['all42_original_file_member_SHA_passed'] and receipt['all7_original_directory_members_checked']
    frozen = BASE/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
    assert sha(frozen)=='c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
    inventory = P.parent/f'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-{receipt["rank"]}.json'
    inventory_sha = sha(inventory)
    assert any(Path(row['path']).resolve()==inventory.resolve() and row['sha256']==inventory_sha for row in read(frozen)['source_pins'])
    inv = read(inventory)
    assert inv['archive_sha256']==receipt['registered_archive_SHA_before_and_after']
    assert inv['archive_bytes']==receipt['registered_archive_bytes_before_and_after']
    expected = {row['name']:row for row in inv['files'] if row['name'].startswith(f'rank-{receipt["rank"]}/{sid}/')}
    rows = receipt['all7_selected_files_external_full_SHA_readback']
    assert len(rows)==len(expected)==len({row['archive_member'] for row in rows})==7
    for row in rows:
        f = ordinary(row['path'])
        original = expected[row['archive_member']]
        assert f.stat().st_size==row['bytes']==original['bytes']
        assert sha(f)==row['sha256']==original['sha256']
    raw = next(row for row in rows if row['archive_member'].endswith('/sequence-0.sqlite'))
    assert raw['sha256']==v['raw_SQLite_sha256'] and raw['bytes']==v['raw_SQLite_bytes']
    compact = a.directory/f'sequence{sid}.compact.sqlite'
    assert not any(Path(str(compact)+suffix).exists() for suffix in ('-wal','-journal','-shm'))
    assert sha(compact)==v['compact_SQLite_sha256']
    storage = compact.with_suffix('.sqlite.storage.json')
    independent = a.directory/'independent-storage-readback.json'
    assert sha(storage)==v['storage_receipt_sha256']
    assert sha(independent)==v['independent_storage_proof_sha256']
    verified = read(independent)
    assert verified['source_sha256']==v['raw_SQLite_sha256']
    assert verified['compact_sha256']==v['compact_SQLite_sha256']
    assert verified['all_original_witness_bytes_independently_equal']
    assert verified['all_original_nonwitness_typed_tables_independently_equal']
    assert verified['schema_and_witness_key_order_preserved']
    decoder = zlib.decompressobj(31)
    encoded, decoded = hashlib.sha256(),hashlib.sha256()
    stored = size = 0
    with ordinary(a.directory/f'sequence{sid}.compact.sqlite.gz').open('rb') as f:
        for block in iter(lambda:f.read(1024**2), b''):
            encoded.update(block)
            stored += len(block)
            raw = decoder.decompress(block)
            decoded.update(raw)
            size += len(raw)
            assert not decoder.unused_data and not decoder.unconsumed_tail
    assert decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
    assert size==compact.stat().st_size==v['sealed']['decoded_bytes']
    assert decoded.hexdigest()==v['compact_SQLite_sha256']
    assert stored==v['sealed']['stored_bytes'] and encoded.hexdigest()==v['sealed']['stored_sha256']
    proof = {'at':datetime.datetime.now().astimezone().isoformat(),'sequence':sid,'seed':1337,
        'source_task':TASK,'actual_pipeline_tool_exit_code':0,
        'observed_tool_exit_sha256':sha(a.observed_tool_exit),'collector_sha256':sha(Path(__file__)),
        'all_original7_SHA_independently_reread_again':True,
        'all_original_nonwitness_typed_tables_independently_equal':True,
        'all_original_witness_bytes_independently_equal':True,'witnesses':verified['witnesses'],
        'raw_SQLite_bytes':v['raw_SQLite_bytes'],'compact_SQLite_bytes':size,'gzip_bytes':stored,
        'compact_sha256':decoded.hexdigest(),'gzip_sha256':encoded.hexdigest(),
        'gzip_single_member_CRC_and_exact_EOF':True,'source_terminal_sha256':sha(result),
        'independent_storage_proof_sha256':sha(independent),
        'compact_reduction_fraction':1-size/v['raw_SQLite_bytes'],
        'gzip_vs_raw_reduction_fraction':1-stored/v['raw_SQLite_bytes'],
        'original_and_intermediate_files_preserved':True,'original_disk_bytes_freed':0,
        'numeric_oracles_recomputed':False,'compact_copy_numeric_acceptance_inherited':False,
        'teacher_modified':False,'full46_accepted':False,'full_A_K_complete':False}
    with a.output.open('x') as f:
        json.dump(proof,f,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(proof))


if __name__=='__main__':
    main()
