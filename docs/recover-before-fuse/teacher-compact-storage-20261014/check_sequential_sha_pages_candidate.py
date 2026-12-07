"""SHA failure, revalidation, window restoration and original cache controls."""
import hashlib,io,unittest
from unittest.mock import patch
import check_selective_sqlite_page_cache_candidate as existing
from sequential_sha_pages_candidate import SequentialSHAPages,SequentialSHASelectivePages,MiB

class Controls(unittest.TestCase):
    def pages(self,raw,**kwargs):
        return SequentialSHAPages(io.BytesIO(raw),offset=0,size=len(raw),window_bytes=4*MiB,
            max_cache_bytes=64*MiB,max_read_bytes=MiB,**kwargs)

    def test_full_SHA_and_cross_window_reads(self):
        raw=bytes(range(251))*(21*MiB//251+1);pages=self.pages(raw)
        self.assertEqual(pages.verify_sha256(hashlib.sha256(raw).hexdigest()),hashlib.sha256(raw).hexdigest())
        self.assertTrue(pages.verified);self.assertEqual(pages.window,4*MiB)
        self.assertFalse(pages.cache);self.assertEqual(pages.cache_bytes,0)
        self.assertLessEqual(pages.peak_cache_bytes,64*MiB)
        self.assertEqual(pages.read_at(4*MiB-123,500),raw[4*MiB-123:4*MiB+377])

    def test_bad_SHA_restores_window_and_revokes_qualification(self):
        pages=self.pages(b'x'*(17*MiB+9))
        with self.assertRaises(ValueError):pages.verify_sha256('0'*64)
        self.assertFalse(pages.verified);self.assertEqual(pages.window,4*MiB)
        self.assertFalse(pages.cache);self.assertEqual(pages.cache_bytes,0)

    def test_reverification_cannot_reuse_previously_qualified_bytes(self):
        raw=b'x'*(17*MiB+9);pages=self.pages(raw);pin=hashlib.sha256(raw).hexdigest()
        pages.verify_sha256(pin);pages.gzip.seek(10*MiB);pages.gzip.write(b'changed')
        with self.assertRaises(ValueError):pages.verify_sha256(pin)
        self.assertFalse(pages.verified);self.assertEqual(pages.window,4*MiB)

    def test_read_error_restores_window(self):
        pages=self.pages(b'x'*(17*MiB+9))
        with patch.object(pages.gzip,'read',side_effect=OSError('synthetic read failure')):
            with self.assertRaises(OSError):pages.verify_sha256('0'*64)
        self.assertFalse(pages.verified);self.assertEqual(pages.window,4*MiB)
        self.assertEqual(pages.cache_bytes,0)

    def test_unapproved_cache_contract_rejected(self):
        for key,value in [('window_bytes',16*MiB),('max_cache_bytes',128*MiB),('max_read_bytes',4*MiB)]:
            options={'offset':0,'size':4096,'window_bytes':4*MiB,'max_cache_bytes':64*MiB,'max_read_bytes':MiB};options[key]=value
            with self.assertRaises(ValueError):SequentialSHAPages(io.BytesIO(b'x'*4096),**options)

def run_controls():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(existing.Controls))
    with patch.object(existing,'SelectiveCachedPages',SequentialSHASelectivePages):
        result=unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful()
    return {'status':'completed','controls':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
      'original_selected_page_controls_retained':True,'real_input_retried':False,'scientific_acceptance':False}
