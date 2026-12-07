"""Controls for establishing member SHA under a frozen whole-archive anchor."""
from pathlib import Path
import copy
import gzip
import hashlib
import io
import json
import tarfile
import datetime
from check_original_batch_source_wire import fixture, archive
from discover_registered_archive_member_SHA import discover

P = Path(__file__).resolve().parent
OUT = P/'registered-archive-member-SHA-discovery-local-controls-20261028.json'


def main():
    assert not OUT.exists()
    checks=[]
    files=fixture();data,inv=archive(files)
    def missing(v):
        result=copy.deepcopy(v)
        for row in result['files']:row.pop('sha256',None)
        return result
    found=discover(io.BytesIO(data),missing(inv))
    assert len(found['files'])==28 and found['members']==33
    for row in found['files']:
        assert row['sha256']==hashlib.sha256(files[row['name']]).hexdigest()
    checks.append('all28_missing_member_hashes_equal_independent_fixture_bytes')
    mixed=missing(inv);mixed['files'][0]['sha256']=inv['files'][0]['sha256']
    assert discover(io.BytesIO(data),mixed)['files']==found['files']
    checks.append('existing_hash_retained_and_missing_hashes_established')
    def reject(name,raw,metadata):
        try:discover(io.BytesIO(raw),metadata)
        except (AssertionError,EOFError,OSError,tarfile.TarError,ValueError,KeyError):
            checks.append(name)
        else:raise AssertionError('invalid archive admitted: '+name)
    wrong=missing(inv);wrong['archive_sha256']='0'*64
    reject('wrong_whole_registered_SHA_rejected',data,wrong)
    wrong=missing(inv);wrong['archive_bytes']+=1
    reject('wrong_whole_registered_size_rejected',data,wrong)
    wrong=missing(inv);wrong['files'][0]['sha256']='0'*64
    reject('contradictory_known_member_SHA_rejected',data,wrong)
    reject('truncated_gzip_rejected',data[:-8],missing(inv))
    corrupt=bytearray(data);corrupt[-8]^=1
    wrong=missing(inv);wrong['archive_sha256']=hashlib.sha256(corrupt).hexdigest()
    reject('gzip_footer_CRC_rejected',bytes(corrupt),wrong)
    duplicate=tarfile.TarInfo('rank-9/0001/plan.json');duplicate.size=len(files[duplicate.name])
    bad,bad_inv=archive(files,[(duplicate,files[duplicate.name])])
    reject('duplicate_tar_member_rejected',bad,missing(bad_inv))
    path=tarfile.TarInfo('../escape');path.size=1
    bad,bad_inv=archive(files,[(path,b'x')])
    reject('path_escape_rejected',bad,missing(bad_inv))
    link=tarfile.TarInfo('rank-9/0001/link');link.type=tarfile.SYMTYPE;link.linkname='/tmp/x'
    bad,bad_inv=archive(files,[(link,b'')])
    reject('symlink_rejected',bad,missing(bad_inv))
    wrong=missing(inv);wrong['unpacked_file_bytes']+=1
    reject('wrong_total_unpacked_bytes_rejected',data,wrong)
    wrong=missing(inv);wrong['members']+=1
    reject('wrong_directory_and_file_count_rejected',data,wrong)
    wrong=missing(inv);wrong['files'][0]['bytes']+=1;wrong['unpacked_file_bytes']+=1
    reject('wrong_member_size_rejected',data,wrong)
    wrong=missing(inv);removed=wrong['files'].pop(0);wrong['unpacked_file_bytes']-=removed['bytes'];wrong['members']-=1
    reject('incomplete_seven_file_sequence_rejected',data,wrong)
    wrong=missing(inv);wrong['files'][0]['name']='rank-8/0000/audit.jsonl';wrong['members']+=2
    reject('mixed_rank_inventory_rejected',data,wrong)
    wrong=missing(inv);wrong['files'][0]['sha256']='not-a-hash'
    reject('malformed_existing_hash_rejected',data,wrong)
    # A member appended after a complete tar terminator must still be found.
    extra=io.BytesIO()
    with tarfile.open(fileobj=extra,mode='w') as tar:
        item=tarfile.TarInfo('hidden');item.size=1;tar.addfile(item,io.BytesIO(b'x'))
    hidden=gzip.compress(gzip.decompress(data)+extra.getvalue(),mtime=0)
    wrong=missing(inv);wrong.update(archive_bytes=len(hidden),archive_sha256=hashlib.sha256(hidden).hexdigest())
    reject('hidden_member_after_tar_padding_rejected',hidden,wrong)
    result={'at':datetime.datetime.now().astimezone().isoformat(),
        'scope':'local source-integrity controls only','checks_passed':len(checks),'checks':checks,
        'fixture_original_file_bytes_independently_hashed':True,
        'requires_actual_registered_archive_SHA_and_platform_binding':True,
        'source_code_pins':{str(P/n):hashlib.sha256((P/n).read_bytes()).hexdigest() for n in [
            'discover_registered_archive_member_SHA.py','check_registered_archive_member_SHA_discovery.py',
            'stream_original_archive_selected_sequence_wire.py','original_source_member_wire.py']},
        'real_source_archive_scanned':False,'numeric_execution':False,
        'teacher_modified':False,'source_deleted':False,'full_A_K_complete':False}
    with OUT.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
