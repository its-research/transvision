"""Small synthetic controls only; never reads real experiment assets."""
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import sqlite3
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import datetime
import importlib.metadata
import sys
import os

import apsw
import indexed_gzip
from range_sqlite_candidate import (VerifiedRangeFile,GzipMemberPages,
    build_block_manifest,canonical,digest,readonly_sqlite,http_range_fetcher,indexed_archive)

TOOL_SOURCE=Path(__file__).resolve().parents[3]/'tools/event_track_v2x'
sys.path.insert(0,str(TOOL_SOURCE))
from verify_compact_teacher_collection import table_digest

MEASUREMENTS=[]


def fixture(directory):
    path=directory/'source.sqlite'
    rng=random.Random(1337)
    with sqlite3.connect(path) as db:
        db.execute('PRAGMA page_size=512')
        db.executescript('CREATE TABLE typed(i INTEGER PRIMARY KEY,n TEXT,b BLOB,r REAL,z);'
                        'CREATE TABLE keyed(k TEXT PRIMARY KEY,v BLOB) WITHOUT ROWID;')
        for i in range(128):
            value=-0.0 if i==0 else 1e-300 if i==1 else -1e300 if i==2 else rng.random()
            db.execute('INSERT INTO typed VALUES(?,?,?,?,?)',
                (i-64,'序列☃\x00'+str(i),rng.randbytes(1500+i),value,None))
            db.execute('INSERT INTO keyed VALUES(?,?)',(str(i),rng.randbytes(64)))
        db.commit()
        expected=list(db.execute('SELECT * FROM typed ORDER BY i'))
        keys=list(db.execute('SELECT * FROM keyed ORDER BY k'))
        digests={name:table_digest(db,name) for name in ('typed','keyed')}
    raw=path.read_bytes();out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w:gz') as tar:
        member=tarfile.TarInfo('rank-0/0000/source.sqlite');member.size=len(raw)
        tar.addfile(member,io.BytesIO(raw))
    compressed=out.getvalue()
    with tarfile.open(fileobj=io.BytesIO(compressed),mode='r:gz') as tar:
        offset=tar.getmember('rank-0/0000/source.sqlite').offset_data
    path.unlink()  # The candidate has no uncompressed source file available.
    return compressed,raw,offset,expected,keys,digests


def source_for(compressed,fetch=None,manifest=None,read_limit=65536):
    if manifest is None:
        manifest=build_block_manifest(io.BytesIO(compressed),expected_bytes=len(compressed),
            expected_sha256=digest(compressed),block_bytes=4096)
    source=VerifiedRangeFile(fetch or (lambda offset,n:compressed[offset:offset+n]),manifest,
        manifest_sha256=digest(canonical(manifest)),expected_archive_sha256=digest(compressed),
        max_cache_bytes=8192,max_read_bytes=read_limit)
    return source,manifest


class Controls(unittest.TestCase):
    def test_sqlite_queries_match_complete_typed_source_without_source_file(self):
        with tempfile.TemporaryDirectory(prefix='rbf-range-sqlite-') as temp:
            root=Path(temp);compressed,raw,offset,expected,keys,digests=fixture(root)
            source,manifest=source_for(compressed,read_limit=1024**2)
            with source,indexed_archive(source,max_decoded_bytes=len(raw)+16384) as (gz,index_report):
                pages=GzipMemberPages(gz,offset=offset,size=len(raw),window_bytes=16384,
                    max_cache_bytes=32768,max_read_bytes=65536)
                self.assertEqual(pages.verify_sha256(digest(raw)),digest(raw))
                with readonly_sqlite(pages) as db:
                    self.assertEqual(list(db.execute('PRAGMA integrity_check')),[('ok',)])
                    self.assertEqual(list(db.execute('SELECT * FROM typed ORDER BY i')),expected)
                    self.assertEqual(list(db.execute('SELECT * FROM keyed ORDER BY k')),keys)
                    self.assertEqual({name:table_digest(db,name) for name in ('typed','keyed')},digests)
                    for i in (63,-64,0,37,-22,5):
                        self.assertEqual(list(db.execute('SELECT * FROM typed WHERE i=?',(i,))),
                                         [r for r in expected if r[0]==i])
                    with self.assertRaises(apsw.ReadOnlyError):
                        db.execute('CREATE TABLE forbidden(x)')
                self.assertLessEqual(pages.peak_cache_bytes,32768)
                self.assertLessEqual(source.peak_cache_bytes,8192)
                self.assertGreater(source.fetches,len(manifest['blocks']))
                MEASUREMENTS.append({'original_SQLite_bytes':len(raw),
                    'compressed_archive_bytes':len(compressed),
                    'verified_compressed_cache_peak_bytes':source.peak_cache_bytes,
                    'decoded_member_cache_peak_bytes':pages.peak_cache_bytes,
                    'range_fetches':source.fetches,'typed_rows':len(expected),
                    'index':index_report,
                    'WITHOUT_ROWID_rows':len(keys),'uncompressed_SQLite_files_remaining':0})
            self.assertEqual(list(root.iterdir()),[])

    def test_wrong_remote_block_rejected_before_bytes_are_used(self):
        compressed=b'a'*20000
        source,_=source_for(compressed,fetch=lambda offset,n:b'x'*n)
        with source,self.assertRaisesRegex(ValueError,'range SHA differs'):source.read(100)

    def test_short_remote_range_is_rejected(self):
        compressed=b'a'*20000
        source,_=source_for(compressed,fetch=lambda offset,n:b'a'*(n-1))
        with source,self.assertRaisesRegex(ValueError,'range length differs'):source.read(100)

    def test_manifest_tamper_is_rejected(self):
        raw=b'a'*20000
        manifest=build_block_manifest(io.BytesIO(raw),expected_bytes=len(raw),
            expected_sha256=digest(raw),block_bytes=4096)
        pin=digest(canonical(manifest));bad=copy.deepcopy(manifest);bad['blocks'][0]='0'*64
        with self.assertRaisesRegex(ValueError,'manifest identity differs'):
            VerifiedRangeFile(lambda o,n:raw[o:o+n],bad,manifest_sha256=pin,
                expected_archive_sha256=digest(raw),max_cache_bytes=8192,max_read_bytes=65536)

    def test_member_binding_required_before_sqlite_open(self):
        class Unverified:verified=False
        with self.assertRaisesRegex(ValueError,'member SHA required'):
            with readonly_sqlite(Unverified()):pass

    def test_wrong_member_offset_or_original_digest_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix='rbf-range-binding-') as temp:
            compressed,raw,offset,*_=fixture(Path(temp));source,_=source_for(compressed)
            with source,indexed_gzip.IndexedGzipFile(fileobj=source,spacing=65536,
                    readbuf_size=16384,buffer_size=16384) as gz:
                pages=GzipMemberPages(gz,offset=offset+1,size=len(raw),window_bytes=16384,
                    max_cache_bytes=32768,max_read_bytes=65536)
                with self.assertRaisesRegex(ValueError,'member SHA differs'):
                    pages.verify_sha256(digest(raw))
                self.assertFalse(pages.verified)

    def test_unbounded_reads_and_wrong_archive_identity_are_rejected(self):
        source,_=source_for(b'a'*20000)
        with source,self.assertRaisesRegex(ValueError,'bounded read required'):source.read()
        with self.assertRaisesRegex(ValueError,'compressed source identity differs'):
            build_block_manifest(io.BytesIO(b'abcd'),expected_bytes=4,
                expected_sha256='0'*64,block_bytes=512)

    def test_noninteger_or_infinite_cache_contract_is_rejected(self):
        raw=b'a'*20000
        manifest=build_block_manifest(io.BytesIO(raw),expected_bytes=len(raw),
            expected_sha256=digest(raw),block_bytes=4096)
        with self.assertRaisesRegex(ValueError,'block/cache bounds'):
            VerifiedRangeFile(lambda o,n:raw[o:o+n],manifest,
                manifest_sha256=digest(canonical(manifest)),expected_archive_sha256=digest(raw),
                max_cache_bytes=float('inf'),max_read_bytes=65536)
        with self.assertRaisesRegex(ValueError,'page-cache bounds'):
            GzipMemberPages(None,offset=0,size=100,window_bytes=16,
                max_cache_bytes=float('inf'),max_read_bytes=64)

    def test_http_requires_exact_partial_representation_before_body_read(self):
        class Response(io.BytesIO):
            status=206
            headers={'Content-Range':'bytes 2-5/10','Content-Length':'4'}
            reads=0
            def read(self,n=-1):self.reads+=1;return super().read(n)
        class Opener:
            def open(self,request,timeout):
                self.request=request
                return response
        opener=Opener()
        for field,value in [('valid',None),('status',200),
                ('Content-Range','bytes 0-3/10'),('Content-Length','10'),('Content-Encoding','gzip')]:
            response=Response(b'cdef');response.headers=dict(Response.headers)
            if field=='status':response.status=value
            elif field!='valid':response.headers[field]=value
            with patch('urllib.request.build_opener',return_value=opener):
                fetch=http_range_fetcher('http://10.100.34.118:8081/registered',
                    'synthetic-token',expected_bytes=10)
                if field=='valid':self.assertEqual(fetch(2,4),b'cdef')
                else:
                    with self.assertRaisesRegex(ValueError,'representation differs'):fetch(2,4)
                    self.assertEqual(response.reads,0)
        with self.assertRaisesRegex(ValueError,'unapproved registered origin'):
            http_range_fetcher('http://example.invalid/other','synthetic-token',expected_bytes=10)

    def test_oversized_finite_allocations_rejected_before_reading(self):
        # Finite integers also need hard bounds: a nominal LRU alone is not
        # a memory contract if one caller-selected window can exceed RAM.
        for changes in ({'window_bytes':17*1024**2},
                        {'max_cache_bytes':129*1024**2},
                        {'max_read_bytes':17*1024**2},
                        {'offset':128*1024**3}):
            args=dict(offset=0,size=100,window_bytes=16,
                      max_cache_bytes=32,max_read_bytes=64)
            args.update(changes)
            with self.assertRaisesRegex(ValueError,'page-cache bounds'):
                GzipMemberPages(None,**args)
        raw=b'a'*20000
        manifest=build_block_manifest(io.BytesIO(raw),expected_bytes=len(raw),
            expected_sha256=digest(raw),block_bytes=4096)
        with self.assertRaisesRegex(ValueError,'block/cache bounds'):
            VerifiedRangeFile(None,manifest,manifest_sha256=digest(canonical(manifest)),
                expected_archive_sha256=digest(raw),max_cache_bytes=129*1024**2,
                max_read_bytes=65536)

    def test_bounded_index_uses_explicit_buffers_and_preserves_random_reads(self):
        import gzip
        raw=b'original archive extent\x00'*100000
        compressed=gzip.compress(raw,mtime=0);source,_=source_for(compressed,read_limit=1024**2)
        with source,indexed_archive(source,max_decoded_bytes=len(raw)) as (gz,report):
            self.assertEqual(report['decoded_archive_bytes'],len(raw))
            self.assertEqual(report['decoder_buffer_bytes'],64*1024**2)
            self.assertEqual(report['compressed_read_buffer_bytes'],1024**2)
            self.assertFalse(report['whole_process_memory_qualified'])
            for offset in (len(raw)-1024,0,1024,100000):
                gz.seek(offset);self.assertEqual(gz.read(512),raw[offset:offset+512])

    def test_index_expansion_limit_rejects_without_materializing_database(self):
        import gzip
        raw=b'x'*2000000;compressed=gzip.compress(raw,mtime=0)
        source,_=source_for(compressed,read_limit=1024**2)
        with source,self.assertRaisesRegex(ValueError,'decoded archive exceeds bound'):
            with indexed_archive(source,max_decoded_bytes=1000000):pass

    def test_multiseek_index_without_full_decoded_file_or_buffer(self):
        import gzip
        unit=bytes(range(256))*4096  # 1MiB, generated software data only.
        extent=len(unit)*192
        with tempfile.TemporaryDirectory(prefix='rbf-index-extent-') as temp:
            path=Path(temp)/'synthetic.gz'
            with gzip.open(path,'wb') as out:
                for _ in range(192):out.write(unit)
            source_bytes=path.stat().st_size
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            with path.open('rb') as incoming:
                manifest=build_block_manifest(incoming,expected_bytes=source_bytes,
                    expected_sha256=sha,block_bytes=65536)
            with path.open('rb') as incoming:
                def fetch(offset,n):incoming.seek(offset);return incoming.read(n)
                source=VerifiedRangeFile(fetch,manifest,manifest_sha256=digest(canonical(manifest)),
                    expected_archive_sha256=sha,max_cache_bytes=2*65536,max_read_bytes=1024**2)
                with source,indexed_archive(source,max_decoded_bytes=extent) as (gz,report):
                    self.assertGreaterEqual(report['index_points'],3)
                    for offset in (extent-4096,0,70*1024**2+17,140*1024**2+129):
                        gz.seek(offset)
                        self.assertEqual(gz.read(2048),
                            bytes((offset+i)%256 for i in range(2048)))
                    MEASUREMENTS.append(dict(report,synthetic_extent_only=True,
                        compressed_file_bytes=source_bytes,full_decoded_file_created=False))


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    record={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'measurements':MEASUREMENTS,'dependencies':{
            n:importlib.metadata.version(n) for n in ('apsw','indexed-gzip')},
        'APSW_SQLite_version':apsw.sqlitelibversion(),'stdlib_SQLite_version':sqlite3.sqlite_version,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path(__file__).with_name('range_sqlite_candidate.py'))},
        'scope':'small local synthetic software controls including HTTP response rejection and existing typed-table digest parity; no real teacher SQLite, Linux resource or frozen numeric qualification',
        'typed_digest_verifier_sha256':hashlib.sha256((TOOL_SOURCE/'verify_compact_teacher_collection.py').read_bytes()).hexdigest(),
        'real_large_database_qualified':False,'old_16GiB_materialized_source_cap_changed':False,
        'deployed':False,'scientific_acceptance':False}
    output=Path(os.environ.get('RBF_CONTROL_OUTPUT',
        str(Path(__file__).with_name('range-sqlite-candidate-controls-20261015.json'))))
    output.write_text(json.dumps(record,indent=2)+'\n')
    sys.exit(0 if result.wasSuccessful() else 1)
