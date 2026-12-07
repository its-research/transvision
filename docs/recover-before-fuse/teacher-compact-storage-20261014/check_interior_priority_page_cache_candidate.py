"""Original cache rejection controls plus bounded-retention invariants."""
import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import check_selective_sqlite_page_cache_candidate as existing
from selective_sqlite_page_cache_candidate import PAGE,HEADER,SLOT
from interior_priority_page_cache_candidate import InteriorPriorityPageCache

class Controls(unittest.TestCase):
    def cache(self,path,slots=16):
        return InteriorPriorityPageCache(path,source_sha256='a'*64,source_bytes=128*PAGE,max_bytes=HEADER+slots*SLOT)
    def page(self,flag):return bytes([flag])+b'x'*(PAGE-1)
    def test_interior_survives_leaf_scan_without_capacity_increase(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.cache(Path(tmp).resolve()/'cache')
            try:
                root=self.page(5);c.put(PAGE,root)
                for i in range(2,100):c.put(i*PAGE,self.page(13))
                self.assertEqual(c.get(PAGE),root)
                self.assertEqual(len(c.index),16);self.assertLessEqual(c.info()['file_bytes'],HEADER+16*SLOT)
                self.assertLessEqual(len(c.protected),2)
            finally:c.close()
    def test_protection_quota_stays_bounded_and_keys_are_resident(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.cache(Path(tmp).resolve()/'cache')
            try:
                for i in range(1,100):
                    c.put(i*PAGE,self.page(2));self.assertLessEqual(len(c.protected),2)
                    self.assertTrue(set(c.protected)<=set(c.index))
                self.assertLessEqual(c.info()['file_bytes'],c.max_bytes)
            finally:c.close()
    def test_protected_record_still_rejects_corrupt_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.cache(Path(tmp).resolve()/'cache')
            try:
                c.put(PAGE,self.page(5));slot=c.index[PAGE]
                os.pwrite(c.fd,b'!',HEADER+slot*SLOT+SLOT-1)
                with self.assertRaises(ValueError):c.get(PAGE)
            finally:c.close()
    def test_extra_protection_metadata_has_fixed_key_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.cache(Path(tmp).resolve()/'cache',slots=40000)
            try:self.assertEqual(c.protected_limit,4096)
            finally:c.close()

def run_controls():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(existing.Controls))
    with patch.object(existing,'BoundedPageCache',InteriorPriorityPageCache):
        result=unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful()
    return {'status':'completed','tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
      'original_cache_controls_retained':True,'scientific_acceptance':False,'real_input_retried':False}
