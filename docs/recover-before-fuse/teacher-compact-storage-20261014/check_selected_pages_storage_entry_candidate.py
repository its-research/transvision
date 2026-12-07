"""Full synthetic original storage gates plus cache lifetime/failure controls."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import check_virtual_teacher_storage_qualification as baseline
import compact_verified_pages_candidate as baseline_pages
import run_virtual_teacher_storage_selected_pages_candidate as candidate


class Controls(baseline.Controls):
    def run_case(self,root,*,bad_pin=False,seal_failure=False):
        # The copied transport adapter loads a distinct, byte-identical original
        # module instance. Aim inherited sealing-fault injection at that instance.
        with patch.object(baseline,'qualify',candidate.qualify),patch.object(baseline_pages,'original',candidate.original):
            result=super().run_case(root,bad_pin=bad_pin,seal_failure=seal_failure)
        self.assertTrue(result['read_metrics']['selected_cache_released_before_seal'])
        self.assertLessEqual(result['read_metrics']['source_phase_file_cap_bytes'],
            result['read_metrics']['aggregate_output_file_cap_bytes'])
        self.assertFalse((root/'qualified/selected-source-pages.cache').exists())
        self.assertTrue((root/'qualified/selected-source-cache.json').exists())
        return result

    def test_cache_released_before_any_sealed_file_write(self):
        with tempfile.TemporaryDirectory(prefix='selected-pages-seal-order-') as tmp:
            root=Path(tmp).resolve();seal=candidate.original.seal_compressed
            def checked(*args,**kwargs):
                self.assertFalse((root/'qualified/selected-source-pages.cache').exists())
                return seal(*args,**kwargs)
            with patch.object(candidate.original,'seal_compressed',checked):self.run_case(root)

    def test_cache_released_before_first_compact_SQLite_connection(self):
        with tempfile.TemporaryDirectory(prefix='selected-pages-first-write-order-') as tmp:
            root=Path(tmp).resolve();connect=candidate.sqlite3.connect
            def checked(*args,**kwargs):
                if Path(args[0]).name=='compact.sqlite':
                    self.assertFalse((root/'qualified/selected-source-pages.cache').exists())
                return connect(*args,**kwargs)
            with patch.object(candidate.sqlite3,'connect',checked):self.run_case(root)

    def test_failed_source_verification_preserves_partial_cache(self):
        with tempfile.TemporaryDirectory(prefix='selected-pages-source-failure-') as tmp:
            root=Path(tmp).resolve()
            with patch.object(candidate.SelectiveCachedPages,'verify_sha256',side_effect=ValueError('synthetic source check failure')):
                with self.assertRaisesRegex(ValueError,'synthetic source check failure'):self.run_case(root)
            self.assertTrue((root/'qualified/selected-source-pages.cache').is_file())
            self.assertFalse((root/'qualified/compact.sqlite').exists())
            self.assertFalse((root/'qualified/storage-qualification.json').exists())


def run_controls():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    from check_selective_sqlite_page_cache_candidate import Controls as CacheControls
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(CacheControls))
    result=unittest.TextTestRunner().run(suite);assert result.wasSuccessful()
    return {'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'scope':'synthetic complete storage entry only; original full integrity/rows/witness/seal/failure gates retained',
        'scientific_acceptance':False,'real_large_database_qualified':False}


if __name__=='__main__':run_controls()
