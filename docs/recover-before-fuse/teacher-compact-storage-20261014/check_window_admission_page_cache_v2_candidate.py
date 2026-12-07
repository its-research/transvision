"""Original cache controls and skipped-offer fail-closed boundary checks."""
import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import check_selective_sqlite_page_cache_candidate as existing
from selective_sqlite_page_cache_candidate import PAGE,HEADER,SLOT
from window_admission_page_cache_candidate import WindowAdmissionPageCache

class Controls(unittest.TestCase):
    def cache(self,path):
        return WindowAdmissionPageCache(path,source_sha256='a'*64,source_bytes=32*1024**2,max_bytes=HEADER+8*SLOT)
    def test_window_boundary_admission_preserves_exact_bytes(self):
        with tempfile.TemporaryDirectory(dir='/output') as tmp:
            c=self.cache(Path(tmp).resolve()/'cache')
            try:
                for offset in (4*1024**2-PAGE,4*1024**2,16*1024**2):c.put(offset,b'x'*PAGE)
                self.assertEqual(c.get(4*1024**2-PAGE),b'x'*PAGE)
                self.assertIsNone(c.get(4*1024**2));self.assertEqual(c.get(16*1024**2),b'x'*PAGE)
                self.assertEqual(c.info()['admission_skips'],1)
                self.assertLessEqual(c.info()['file_bytes'],c.max_bytes)
            finally:c.close()
    def test_skipped_offer_still_rejects_bad_extent_and_payload(self):
        with tempfile.TemporaryDirectory(dir='/output') as tmp:
            c=self.cache(Path(tmp).resolve()/'cache')
            try:
                before=c.path.stat().st_size
                for offset,data in [(4*1024**2+1,b'x'*PAGE),(4*1024**2,b'short'),(36*1024**2,b'x'*PAGE)]:
                    with self.assertRaises(ValueError):c.put(offset,data)
                self.assertEqual(c.path.stat().st_size,before);self.assertEqual(c.info()['pages'],0)
            finally:c.close()
    def test_skipped_offer_still_rejects_corrupt_header(self):
        with tempfile.TemporaryDirectory(dir='/output') as tmp:
            c=self.cache(Path(tmp).resolve()/'cache')
            try:
                os.pwrite(c.fd,b'!',0)
                with self.assertRaises(ValueError):c.put(4*1024**2,b'x'*PAGE)
            finally:c.close()
    def test_sampled_record_still_rejects_corruption(self):
        with tempfile.TemporaryDirectory(dir='/output') as tmp:
            c=self.cache(Path(tmp).resolve()/'cache')
            try:
                offset=16*1024**2;c.put(offset,b'x'*PAGE);slot=c.index[offset]
                os.pwrite(c.fd,b'!',HEADER+slot*SLOT+SLOT-1)
                with self.assertRaises(ValueError):c.get(offset)
            finally:c.close()

def run_controls():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(existing.Controls))
    with patch.object(existing,'BoundedPageCache',WindowAdmissionPageCache):
        result=unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful()
    return {'status':'completed','tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
      'original_cache_controls_retained':True,'scientific_acceptance':False,'real_input_retried':False}
