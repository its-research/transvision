"""Exercise provenance failures without touching existing collection files."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ENTRY = Path(__file__).with_name('audit_collected_teacher1337_receipt.py')
spec = importlib.util.spec_from_file_location('receipt_audit', ENTRY)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
COLLECTION = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-first0037-collection-20261028T2242')
PROOF = COLLECTION/'first0037-complete-source-target-factor-readback.json'


class CollectionGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v = COLLECTION/'readback/output/verification'
        cls.docs = [m.load(PROOF),
                    m.load(COLLECTION/'readback/first0037-complete-cache-candidate-contract.json'),
                    m.load(v/'sequence-numeric-result.json'),
                    m.load(v/'original-factors.json'), m.load(v/'independent-storage.json'),
                    m.load(v/'terminal.json'),
                    next(r for r in m.load(m.INDEX)['rows'] if r['sequence']=='0037')]
        cls.common = m.original_module()

    def test_real_complete_collection(self):
        self.assertTrue(m.audit(PROOF)['collection_metadata_audit_passed'])

    def test_tampered_semantic_or_provenance_fields_rejected(self):
        changes = [
            (0, ['actual_container_exit_code'], 1),
            (0, ['all7_original_source_members_current_SHA_reread'], False),
            (0, ['registered_original_archive_size_SHA_refreshed'], False),
            (0, ['semantic_ATOL_RTOL'], [1e-7, 1e-7]),
            (0, ['factor_ATOL_RTOL'], [1e-3, 1e-3]),
            (0, ['factor_rows'], 4357),
            (1, ['task_id'], 'other-production-source'),
            (1, ['expected_events'], 118),
            (2, ['sequence_id'], '0055'),
            (2, ['original_database_sha256'], '0'*64),
            (2, ['unchanged_six_oracles_complete'], False),
            (2, ['numeric', 'runtime_raw_cache203_context', 'final_model_sha256'], '0'*64),
            (2, ['numeric', 'action', 'capacity_undecided_counted_as_optimal'], True),
            (3, ['factor_report', 'rows'], 4357),
            (4, ['all_raw_witness_SHA_pass'], False),
            (5, ['status'], 'running'),
        ]
        for doc, keys, value in changes:
            with self.subTest(document=doc, field=keys):
                docs = copy.deepcopy(self.docs)
                target = docs[doc]
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                with self.assertRaises(AssertionError):
                    m.semantic_gates(*docs, self.common)

    def test_no_absolute_error_only_gate_added(self):
        # Original factor tolerances already passed in the frozen collector.
        # This audit must not reinterpret relative tolerance as max_abs <= atol.
        docs = copy.deepcopy(self.docs)
        value = docs[3]['factor_report']['atol'] * 2
        docs[3]['factor_report']['max_abs_error'] = value
        docs[0]['original_factor_report']['max_abs_error'] = value
        m.semantic_gates(*docs, self.common)


if __name__ == '__main__':
    unittest.main()
