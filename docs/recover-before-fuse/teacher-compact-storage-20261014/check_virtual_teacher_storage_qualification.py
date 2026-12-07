"""End-to-end synthetic storage controls, never numerical teacher acceptance."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from check_compact_verified_pages_candidate import fixture
from range_sqlite_candidate import canonical,digest
from run_virtual_teacher_storage_qualification import qualify


class Controls(unittest.TestCase):
    def run_case(self,root,*,bad_pin=False,seal_failure=False):
        source,binding,member,expected,typed=fixture(root)
        fetch=source.fetch;source.close()
        binding.update(status='completed',task_id='synthetic-original-producer',
                       source_pins={'scanner':'synthetic-source-pin'})
        if seal_failure:
            from compact_verified_pages_candidate import original
            context=patch.object(original,'seal_compressed',side_effect=ValueError('synthetic sealing failure'))
        else:
            from contextlib import nullcontext
            context=nullcontext()
        with context:
            result=qualify(binding,binding_sha256='0'*64 if bad_pin else digest(canonical(binding)),
                expected_task_id=binding['task_id'],expected_archive_sha256=binding['block_manifest']['sha256'],
                expected_scan_source_pins=binding['source_pins'],member_name=member,fetch=fetch,
                destination=root/'qualified',max_compact_bytes=4*1024**2)
        return result

    def test_full_roundtrip_seal_and_release_only_own_verified_scratch(self):
        with tempfile.TemporaryDirectory(prefix='rbf-virtual-endtoend-') as tmp:
            root=Path(tmp).resolve();result=self.run_case(root);out=root/'qualified'
            self.assertFalse((root/'original.sqlite').exists())
            self.assertFalse((out/'compact.sqlite').exists())
            self.assertTrue((out/'compact.sqlite.storage.json').exists())
            raw=gzip.decompress((out/'compact.sqlite.gz').read_bytes())
            self.assertEqual(digest(raw),result['encoding']['decoded_sha256'])
            self.assertEqual(result['independent_witnesses'],24)
            self.assertFalse(result['full_teacher_target_acceptance'])
            self.assertFalse(result['full_cohort_qualified'])
            proof=(out/'storage-qualification.json').read_bytes()
            terminal=json.loads((out/'terminal.json').read_bytes())
            self.assertEqual(terminal['storage_qualification_sha256'],digest(proof))
            self.assertTrue(terminal['own_verified_compact_scratch_released'])

    def test_unadmitted_binding_refused_before_any_destination(self):
        with tempfile.TemporaryDirectory(prefix='rbf-virtual-refusal-') as tmp:
            root=Path(tmp).resolve()
            with self.assertRaisesRegex(ValueError,'binding differs'):self.run_case(root,bad_pin=True)
            self.assertFalse((root/'qualified').exists())

    def test_sealing_failure_preserves_raw_compact_and_receipt_without_success(self):
        with tempfile.TemporaryDirectory(prefix='rbf-virtual-seal-failure-') as tmp:
            root=Path(tmp).resolve()
            with self.assertRaisesRegex(ValueError,'synthetic sealing failure'):
                self.run_case(root,seal_failure=True)
            out=root/'qualified'
            self.assertTrue((out/'compact.sqlite').exists())
            self.assertTrue((out/'compact.sqlite.storage.json').exists())
            self.assertFalse((out/'storage-qualification.json').exists())
            self.assertFalse((out/'terminal.json').exists())


if __name__=='__main__':unittest.main()
