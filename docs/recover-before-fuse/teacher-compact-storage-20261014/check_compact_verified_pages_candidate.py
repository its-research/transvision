"""Synthetic full migration and failure-retention controls for virtual sources."""
import io
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zlib

from range_sqlite_candidate import (canonical,digest,VerifiedRangeFile,
    indexed_archive,GzipMemberPages)
from scan_range_archive_binding_candidate import scan
from compact_verified_pages_candidate import compact_pages

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools/event_track_v2x'))
from compact_teacher_reader import decode
from verify_compact_teacher_collection import table_digest


def fixture(root,corrupt=False):
    source=root/'original.sqlite';expected={}
    with sqlite3.connect(source) as db:
        db.executescript('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER NOT NULL,payload BLOB NOT NULL);'
            'CREATE TABLE events(ordinal INTEGER PRIMARY KEY,payload BLOB,n TEXT);'
            'CREATE TABLE meta(k TEXT PRIMARY KEY,v BLOB) WITHOUT ROWID;'
            'CREATE VIEW event_view AS SELECT * FROM events;')
        for i in range(24):
            raw=canonical({'kind':'synthetic-witness','prefixes':list(range(1024)),
                           'revision':i,'frontier':[i,i+1]})
            expected[digest(raw)]=raw
            db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)',
                (digest(raw),len(raw),zlib.compress(raw,1)))
        if corrupt:db.execute("UPDATE priority_probe_witnesses SET payload=x'00' WHERE rowid=1")
        db.execute('INSERT INTO events VALUES(?,?,?)',(17,b'audit\x00\xff','原始☃'))
        db.execute('INSERT INTO meta VALUES(?,?)',('original',b'bytes'))
        db.commit();typed={n:table_digest(db,n) for n in ('events','meta')}
    raw=source.read_bytes();source.unlink()
    member='rank-2/0002/sequence-0.sqlite';out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w:gz') as tar:
        m=tarfile.TarInfo(member);m.size=len(raw);tar.addfile(m,io.BytesIO(raw))
    compressed=out.getvalue();inv={'archive_bytes':len(compressed),
        'archive_sha256':digest(compressed),'members':1,'unpacked_file_bytes':len(raw),
        'files':[{'name':member,'bytes':len(raw),'sha256':digest(raw)}]}
    binding=scan(io.BytesIO(compressed),inv,inventory_sha256=digest(canonical(inv)),block_bytes=65536)
    manifest=binding['block_manifest']
    source=VerifiedRangeFile(lambda o,n:compressed[o:o+n],manifest,
        manifest_sha256=binding['block_manifest_sha256'],expected_archive_sha256=digest(compressed),
        max_cache_bytes=2*65536,max_read_bytes=1024**2)
    return source,binding,member,expected,typed


class Controls(unittest.TestCase):
    def run_case(self,root,*,corrupt=False,finish_failure=False,bad_pin=False):
        source,binding,member,expected,typed=fixture(root,corrupt)
        with source,indexed_archive(source,max_decoded_bytes=1024**2) as (gz,report):
            extent=binding['files'][0]
            pages=GzipMemberPages(gz,offset=extent['offset'],size=extent['bytes'],
                window_bytes=16384,max_cache_bytes=32768,max_read_bytes=65536)
            count=0;verify=pages.verify_sha256
            def final_check(sha):
                nonlocal count
                count+=1
                if finish_failure and count==2:raise ValueError('synthetic final source reread failure')
                return verify(sha)
            with patch.object(pages,'verify_sha256',side_effect=final_check):
                report=compact_pages(pages,root/'compact.sqlite',binding,
                    binding_sha256='0'*64 if bad_pin else digest(canonical(binding)),
                    member_name=member,max_output_bytes=4*1024**2)
        return report,expected,typed

    def test_all_witnesses_tables_schema_and_final_source_SHA_preserved(self):
        with tempfile.TemporaryDirectory(prefix='rbf-virtual-compact-') as tmp:
            root=Path(tmp).resolve();report,expected,typed=self.run_case(root)
            self.assertFalse((root/'original.sqlite').exists())
            self.assertTrue(report['all_witness_raw_bytes_equal'])
            self.assertFalse(report['scientific_acceptance'])
            self.assertFalse(report['original_database_byte_identity'])
            self.assertEqual(report['witnesses'],24)
            with sqlite3.connect(root/'compact.sqlite') as db:
                self.assertEqual({n:table_digest(db,n) for n in typed},typed)
                for key,raw in expected.items():self.assertEqual(decode(db,key),raw)
                self.assertIsNotNone(db.execute("SELECT name FROM sqlite_master WHERE type='view' AND name='event_view'").fetchone())
            self.assertTrue((root/'compact.sqlite.storage.json').exists())

    def test_bad_binding_refused_before_destination_creation(self):
        with tempfile.TemporaryDirectory(prefix='rbf-virtual-binding-') as tmp:
            root=Path(tmp).resolve()
            with self.assertRaisesRegex(ValueError,'binding pin'):self.run_case(root,bad_pin=True)
            self.assertFalse((root/'compact.sqlite').exists())

    def test_corrupt_witness_preserves_partial_output_without_success_receipt(self):
        with tempfile.TemporaryDirectory(prefix='rbf-virtual-corrupt-') as tmp:
            root=Path(tmp).resolve()
            with self.assertRaises((ValueError,zlib.error)):self.run_case(root,corrupt=True)
            self.assertTrue((root/'compact.sqlite').exists())
            self.assertFalse((root/'compact.sqlite.storage.json').exists())

    def test_final_original_source_reread_failure_preserves_output_without_receipt(self):
        with tempfile.TemporaryDirectory(prefix='rbf-virtual-final-') as tmp:
            root=Path(tmp).resolve()
            with self.assertRaisesRegex(ValueError,'final source reread failure'):
                self.run_case(root,finish_failure=True)
            self.assertTrue((root/'compact.sqlite').exists())
            self.assertFalse((root/'compact.sqlite.storage.json').exists())


if __name__=='__main__':unittest.main()
