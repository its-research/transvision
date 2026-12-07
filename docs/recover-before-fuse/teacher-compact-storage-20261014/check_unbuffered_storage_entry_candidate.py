"""Full synthetic SQLite/storage controls for the unbuffered entry."""
from unittest.mock import patch
import unittest

import check_virtual_teacher_storage_qualification as baseline
import run_virtual_teacher_storage_unbuffered_candidate as candidate


class Controls(baseline.Controls):
    def run_case(self, root, *, bad_pin=False, seal_failure=False):
        with patch.object(baseline, 'qualify', candidate.qualify):
            result = super().run_case(root, bad_pin=bad_pin, seal_failure=seal_failure)
        index = result['read_metrics']['index']
        self.assertTrue(index['CRC_checks_enabled'])
        self.assertTrue(index['automatic_index_rebuild_disabled'])
        self.assertTrue(index['random_read_buffered_prefetch_bypassed'])
        self.assertEqual(index['completed_scan_binding_sha256'],
                         result['source_binding_canonical_sha256'])
        return result


def run_controls():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    assert suite.countTestCases() == 3
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    assert result.wasSuccessful()
    return {'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
            'scope': 'synthetic full SQLite/witness/seal/failure-retention entry controls only',
            'scientific_acceptance': False, 'real_large_database_qualified': False}


if __name__ == '__main__':
    run_controls()
