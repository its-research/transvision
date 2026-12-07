"""Cache binding, corruption, capacity and exact-byte controls."""
import hashlib
import io
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from selective_sqlite_page_cache_candidate import BoundedPageCache,SelectiveCachedPages,PAGE,HEADER,SLOT


class Controls(unittest.TestCase):
    def cache(self,path,pages=3,source_bytes=64*PAGE,pin='a'*64):
        return BoundedPageCache(path,source_sha256=pin,source_bytes=source_bytes,max_bytes=HEADER+pages*SLOT)

    def test_LRU_eviction_and_strict_file_cap(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            c=self.cache(Path(tmp).resolve()/'pages.bin')
            try:
                for i in range(3):c.put(i*PAGE,bytes([i])*PAGE)
                self.assertEqual(c.get(0),b'\0'*PAGE)
                c.put(3*PAGE,b'x'*PAGE)
                self.assertIsNone(c.get(PAGE));self.assertEqual(c.get(0),b'\0'*PAGE)
                self.assertEqual(c.get(3*PAGE),b'x'*PAGE)
                for i in range(4,32):c.put(i*PAGE,bytes([i])*PAGE)
                self.assertLessEqual(c.info()['file_bytes'],HEADER+3*SLOT)
                self.assertEqual(c.info()['pages'],3)
            finally:c.close()
            self.assertTrue(c.path.exists())

    def test_corrupt_record_and_header_rejected(self):
        for header in (True,False):
            with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
                c=self.cache(Path(tmp).resolve()/'pages.bin');c.put(0,b'a'*PAGE)
                try:
                    os.pwrite(c.fd,b'X',0 if header else HEADER+SLOT-1)
                    with self.assertRaises(ValueError):c.get(0)
                finally:c.close()

    def test_wrong_offset_and_immutable_content_rejected(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            c=self.cache(Path(tmp).resolve()/'pages.bin')
            try:
                for offset in (-1,1,64*PAGE,True):
                    with self.assertRaises(ValueError):c.put(offset,b'a'*PAGE)
                with self.assertRaises(ValueError):c.put(0,b'a')
                c.put(0,b'a'*PAGE)
                with self.assertRaises(ValueError):c.put(0,b'b'*PAGE)
            finally:c.close()

    def test_exclusive_path_and_cap_validation(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            path=Path(tmp).resolve()/'pages.bin';path.write_bytes(b'preserve')
            with self.assertRaises(FileExistsError):self.cache(path)
            self.assertEqual(path.read_bytes(),b'preserve')
            for cap in (True,0,HEADER+SLOT-1,8*1024**3+1):
                with self.assertRaises(ValueError):BoundedPageCache(path,source_sha256='a'*64,source_bytes=PAGE,max_bytes=cap)

    def test_replaced_path_never_deleted(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            path=Path(tmp).resolve()/'pages.bin';c=self.cache(path)
            try:
                path.rename(path.with_suffix('.original'));path.write_bytes(b'preserve replacement')
                with self.assertRaises(ValueError):c.release_owned_after_verified_use()
                self.assertEqual(path.read_bytes(),b'preserve replacement')
            finally:c.close()

    def test_free_reserve_refused_before_file_creation(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            path=Path(tmp).resolve()/'pages.bin'
            with patch('selective_sqlite_page_cache_candidate.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaises(ValueError):
                    BoundedPageCache(path,source_sha256='a'*64,source_bytes=PAGE,
                        max_bytes=HEADER+SLOT,min_free_bytes=8192)
            self.assertFalse(path.exists())

    def test_non_SQLite_source_cannot_be_admitted(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            raw=b'a'*PAGE;pin=hashlib.sha256(raw).hexdigest()
            c=self.cache(Path(tmp).resolve()/'pages.bin',source_bytes=len(raw),pin=pin)
            try:
                pages=SelectiveCachedPages(io.BytesIO(raw),offset=0,size=len(raw),window_bytes=4*1024**2,
                    max_cache_bytes=64*1024**2,max_read_bytes=1024**2,disk_cache=c)
                with self.assertRaises(ValueError):pages.verify_sha256(pin)
                self.assertFalse(pages.verified);self.assertFalse(pages.cache_ready)
            finally:c.close()

    def test_complete_SHA_before_cache_and_exact_cached_bytes(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            root=Path(tmp).resolve();source=root/'source.sqlite'
            with sqlite3.connect(source) as db:
                db.execute('CREATE TABLE x(k INTEGER PRIMARY KEY,v BLOB)')
                db.execute('INSERT INTO x VALUES(?,?)',(1,b'a'*10000));db.commit()
            raw=source.read_bytes();pin=hashlib.sha256(raw).hexdigest()
            c=self.cache(root/'pages.bin',pages=4,source_bytes=len(raw),pin=pin)
            try:
                pages=SelectiveCachedPages(io.BytesIO(raw),offset=0,size=len(raw),
                    window_bytes=4*1024**2,max_cache_bytes=64*1024**2,max_read_bytes=1024**2,disk_cache=c)
                self.assertEqual(pages.verify_sha256(pin),pin)
                self.assertTrue(pages.verified);self.assertEqual(c.info()['pages'],0)
                self.assertEqual(pages.read_at(0,PAGE),raw[:PAGE]);self.assertEqual(c.info()['pages'],1)
                pages.cache.clear();pages.cache_bytes=0
                with patch.object(pages.gzip,'read',side_effect=AssertionError('must use verified cached page')):
                    self.assertEqual(pages.read_at(0,PAGE),raw[:PAGE])
                self.assertEqual(pages.verify_sha256(pin),pin)
                self.assertEqual(pages.read_at(PAGE-3,10),raw[PAGE-3:PAGE+7])
                with self.assertRaises(ValueError):pages.verify_sha256('b'*64)
                self.assertFalse(pages.verified);self.assertFalse(pages.cache_ready)
                c.release_owned_after_verified_use();self.assertFalse(c.path.exists())
            finally:c.close()


def run_controls():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    result=unittest.TextTestRunner().run(suite);assert result.wasSuccessful()
    return {'tests':result.testsRun,'errors':len(result.errors),'failures':len(result.failures)}


if __name__=='__main__':run_controls()
