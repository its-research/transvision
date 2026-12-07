"""Synthetic full-pipeline controls; never changes a live storage process."""
from unittest.mock import patch
import unittest

import check_virtual_teacher_storage_qualification as baseline
import run_virtual_teacher_storage_qualification as pipeline
from indexed_archive_from_binding_candidate import indexed_from_binding
from range_sqlite_candidate import canonical, digest


class Controls(baseline.Controls):
    def run_case(self, root, *, bad_pin=False, seal_failure=False):
        original_fixture = baseline.fixture
        captured = []

        def capture_fixture(path):
            result = original_fixture(path)
            captured.append(result[1])
            return result

        def explicit_index(source, *, max_decoded_bytes):
            self.assertEqual(len(captured), 1)
            binding = captured[0]
            self.assertEqual(max_decoded_bytes, binding['decoded_archive_bytes'])
            return indexed_from_binding(source, binding,
                                        binding_sha256=digest(canonical(binding)))

        # Only this synthetic invocation substitutes the index factory. All
        # compaction, independent byte checks, sealing and failure retention
        # remain the already tested pipeline functions and controls.
        with patch.object(baseline, 'fixture', capture_fixture), \
                patch.object(pipeline, 'indexed_archive', explicit_index):
            result = super().run_case(root, bad_pin=bad_pin, seal_failure=seal_failure)
        self.assertTrue(result['read_metrics']['index']['CRC_checks_enabled'])
        self.assertTrue(result['read_metrics']['index']['automatic_index_rebuild_disabled'])
        self.assertEqual(result['read_metrics']['index']['completed_scan_binding_sha256'],
                         result['source_binding_canonical_sha256'])
        return result


if __name__ == '__main__':
    unittest.main()
