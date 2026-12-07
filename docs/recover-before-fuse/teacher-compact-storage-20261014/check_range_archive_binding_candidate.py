"""Synthetic controls for the no-extraction archive binding scanner."""
import copy
import gzip
import io
import json
from pathlib import Path
import tarfile
import unittest

from range_sqlite_candidate import canonical,digest,build_block_manifest
from scan_range_archive_binding_candidate import scan


def fixture():
    bodies={'rank-2/0002/sequence-0.sqlite':b'original typed database bytes'*1400,
            'rank-2/0002/'+('long-name-'*14)+'.json':b'original audit\x00'*300}
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w:gz',format=tarfile.PAX_FORMAT) as tar:
        folder=tarfile.TarInfo('rank-2');folder.type=tarfile.DIRTYPE;tar.addfile(folder)
        for name,body in bodies.items():
            member=tarfile.TarInfo(name);member.size=len(body);tar.addfile(member,io.BytesIO(body))
    raw=out.getvalue()
    return raw,{'archive_bytes':len(raw),'archive_sha256':digest(raw),
        'members':3,'unpacked_file_bytes':sum(map(len,bodies.values())),
        'files':[{'name':n,'bytes':len(b),'sha256':digest(b)} for n,b in bodies.items()]},bodies


class Controls(unittest.TestCase):
    def test_full_original_identity_offsets_and_independent_block_hashes(self):
        raw,inv,bodies=fixture()
        result=scan(io.BytesIO(raw),inv,inventory_sha256=digest(canonical(inv)),block_bytes=64)
        expected=build_block_manifest(io.BytesIO(raw),expected_bytes=len(raw),
            expected_sha256=digest(raw),block_bytes=64)
        self.assertEqual(result['block_manifest'],expected)
        decoded=gzip.decompress(raw)
        self.assertEqual(result['decoded_archive_bytes'],len(decoded))
        for member in result['files']:
            self.assertEqual(decoded[member['offset']:member['offset']+member['bytes']],bodies[member['name']])
        self.assertLessEqual(result['compressed_block_buffer_peak_bytes'],64)
        self.assertEqual(result['persistent_archive_bytes'],0)
        self.assertEqual(result['extracted_SQLite_bytes'],0)

    def test_wrong_member_hash_and_inventory_pin_rejected(self):
        raw,inv,_=fixture()
        with self.assertRaisesRegex(ValueError,'inventory pin'):
            scan(io.BytesIO(raw),inv,inventory_sha256='0'*64)
        inv['files'][0]['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'full member SHA'):
            scan(io.BytesIO(raw),inv,inventory_sha256=digest(canonical(inv)))

    def test_decoded_tail_after_tar_end_marker_remains_bounded(self):
        raw,inv,_=fixture();expanded=gzip.decompress(raw)
        raw=gzip.compress(expanded+b'x'*100000,mtime=0)
        inv.update(archive_bytes=len(raw),archive_sha256=digest(raw))
        with self.assertRaisesRegex(ValueError,'decoded stream bound'):
            scan(io.BytesIO(raw),inv,inventory_sha256=digest(canonical(inv)),
                 max_decoded_bytes=len(expanded)+10)

    def test_registered_compressed_identity_and_member_coverage_required(self):
        raw,inv,_=fixture();inv['archive_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'full compressed identity'):
            scan(io.BytesIO(raw),inv,inventory_sha256=digest(canonical(inv)))
        raw,inv,_=fixture();inv['members']+=1
        with self.assertRaisesRegex(ValueError,'inventory coverage'):
            scan(io.BytesIO(raw),inv,inventory_sha256=digest(canonical(inv)))

    def test_extended_metadata_bounded_before_tarfile_buffers_it(self):
        out=io.BytesIO()
        with tarfile.open(fileobj=out,mode='w:gz',format=tarfile.PAX_FORMAT) as tar:
            m=tarfile.TarInfo('ordinary');m.size=1;m.pax_headers={'comment':'x'*70000}
            tar.addfile(m,io.BytesIO(b'x'))
        raw=out.getvalue();inv={'archive_bytes':len(raw),'archive_sha256':digest(raw),
            'members':1,'unpacked_file_bytes':1,
            'files':[{'name':'ordinary','bytes':1,'sha256':digest(b'x')}]}
        with self.assertRaisesRegex(ValueError,'tar metadata exceeds bound'):
            scan(io.BytesIO(raw),inv,inventory_sha256=digest(canonical(inv)))


if __name__=='__main__':unittest.main()
