"""Exercise the separately frozen candidate entry with synthetic inputs only."""
from unittest.mock import patch
import unittest

import check_virtual_teacher_storage_qualification as baseline
import run_virtual_teacher_storage_explicit_index_candidate as candidate


class Controls(baseline.Controls):
    def run_case(self, root, *, bad_pin=False, seal_failure=False):
        with patch.object(baseline, 'qualify', candidate.qualify):
            result = super().run_case(root, bad_pin=bad_pin, seal_failure=seal_failure)
        self.assertTrue(result['read_metrics']['index']['CRC_checks_enabled'])
        self.assertTrue(result['read_metrics']['index']['automatic_index_rebuild_disabled'])
        self.assertEqual(result['read_metrics']['index']['completed_scan_binding_sha256'],
                         result['source_binding_canonical_sha256'])
        return result


if __name__ == '__main__':
    unittest.main()
