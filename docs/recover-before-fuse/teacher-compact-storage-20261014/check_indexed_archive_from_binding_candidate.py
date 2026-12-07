"""Software controls for explicit indexing of a complete byte-bound archive."""
import io
from pathlib import Path
import tempfile
import unittest

from check_range_sqlite_candidate import fixture
from range_sqlite_candidate import (canonical,digest,VerifiedRangeFile,
    GzipMemberPages,readonly_sqlite)
from scan_range_archive_binding_candidate import scan
from indexed_archive_from_binding_candidate import indexed_from_binding
from verify_compact_teacher_collection import table_digest


class Controls(unittest.TestCase):
    def fixture(self,root):
        compressed,raw,offset,rows,keys,typed=fixture(root)
        inv={'archive_bytes':len(compressed),'archive_sha256':digest(compressed),
            'members':1,'unpacked_file_bytes':len(raw),'files':[
                {'name':'rank-0/0000/source.sqlite','bytes':len(raw),'sha256':digest(raw)}]}
        binding=scan(io.BytesIO(compressed),inv,inventory_sha256=digest(canonical(inv)),block_bytes=4096)
        binding.update(status='completed',scope='synthetic byte-admission fixture only')
        source=VerifiedRangeFile(lambda o,n:compressed[o:o+n],binding['block_manifest'],
            manifest_sha256=binding['block_manifest_sha256'],expected_archive_sha256=digest(compressed),
            max_cache_bytes=8192,max_read_bytes=1024**2)
        return source,binding,raw,rows,keys,typed

    def test_full_index_typed_SQLite_and_member_SHA_match_original_without_raw_file(self):
        with tempfile.TemporaryDirectory(prefix='rbf-native-index-') as tmp:
            root=Path(tmp);source,binding,raw,rows,keys,typed=self.fixture(root)
            with source,indexed_from_binding(source,binding,binding_sha256=digest(canonical(binding))) as (gz,report):
                self.assertTrue(report['CRC_checks_enabled'])
                self.assertTrue(report['automatic_index_rebuild_disabled'])
                member=binding['files'][0]
                pages=GzipMemberPages(gz,offset=member['offset'],size=len(raw),
                    window_bytes=16384,max_cache_bytes=32768,max_read_bytes=65536)
                self.assertEqual(pages.verify_sha256(digest(raw)),digest(raw))
                with readonly_sqlite(pages) as db:
                    self.assertEqual(list(db.execute('SELECT * FROM typed ORDER BY i')),rows)
                    self.assertEqual(list(db.execute('SELECT * FROM keyed ORDER BY k')),keys)
                    self.assertEqual({name:table_digest(db,name) for name in typed},typed)
            self.assertEqual(list(root.iterdir()),[])

    def test_unadmitted_binding_rejected_before_reading(self):
        with tempfile.TemporaryDirectory(prefix='rbf-index-admission-') as tmp:
            source,binding,*_=self.fixture(Path(tmp))
            with source,self.assertRaisesRegex(ValueError,'admitted complete byte-scan'):
                with indexed_from_binding(source,binding,binding_sha256='0'*64):pass
            self.assertEqual(source.fetches,0)

    def test_wrong_decoded_extent_rejected_before_reader_admission(self):
        with tempfile.TemporaryDirectory(prefix='rbf-index-extent-') as tmp:
            source,binding,*_=self.fixture(Path(tmp));binding['decoded_archive_bytes']+=1
            with source,self.assertRaisesRegex(ValueError,'decoded extent/point count differs'):
                with indexed_from_binding(source,binding,binding_sha256=digest(canonical(binding))):pass


if __name__=='__main__':unittest.main()
