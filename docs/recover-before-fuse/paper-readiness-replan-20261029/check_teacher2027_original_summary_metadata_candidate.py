"""Unexecuted Linux synthetic summary controls; no DB/model/oracle imports."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
import teacher2027_original_summary_metadata_candidate as target

PREVIOUS = Path('/home/lbin/rbf-approved-teacher2027-cohort-and0040-source-checks-20261106-once')
DRIVER = Path('/home/lbin/rbf-mainforest-reference-alias-package-preparation-20261102/job/frozen/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004')
PREREQUISITE = Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher2027-prerequisite-format-audit-20261103/original-prerequisites.py')


class SummaryProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        helper = PREVIOUS/'check_teacher2027_original_cohort_metadata_candidate.py'
        assert hashlib.sha256(helper.read_bytes()).hexdigest() == '7ea7d539b9e6a09527e90a9fc57a2cc1fa78377d4a3283f7eedbdf060924ee14'
        sys.path.insert(0, str(PREVIOUS))
        try:
            spec = importlib.util.spec_from_file_location('existing_synthetic_fixture_only', helper)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        cls.fixture = staticmethod(module.fixture)
        freeze = json.loads(target.pinned(DRIVER/'source-freeze.json', target.FREEZE_SHA))
        cls.driver_sha = freeze['sources']['accept_final_refit_cohort.py']
        cls.driver = target.pinned(DRIVER/'accept_final_refit_cohort.py', cls.driver_sha)
        cls.protocol = target.pinned(PREREQUISITE, target.PREREQUISITE_SHA)

    def inputs(self):
        parts, _ = self.fixture()
        for p in parts:
            p['fresh_state']['max_abs_error'] = 0.0
            p['structure']['max_abs_arithmetic_error'] = 0.0
            p['conditional_action_search']['max_abs_arithmetic_error'] = 0.0
            p['runtime_raw_cache203_context']['max_abs_error'] = {'synthetic': 0.0}
        model = dict(seed=2027, final_model_sha256='b'*64, original_model_sha256='d'*64,
                     old_model_full_forest_acceptance_inherited=False)
        return parts, model

    def run_case(self, parts, model):
        return target.evaluate(self.driver, self.driver_sha, self.protocol, parts, model)

    def test_positive_capacity_keeps_original_nonoptimal_semantics(self):
        result = self.run_case(*self.inputs())
        counts = result['counts_and_capacity_semantics']
        self.assertEqual(counts['capacity_undecided_component_decisions'], 46)
        self.assertFalse(counts['conditional_full_legal_action_search_and_declared_gap_verified'])
        for key in ('teacher_prerequisite_qualified', 'teacher_task_created',
                    'ledger_modified', 'acceptance_receipt_created', 'byte_admission_receipt_created'):
            self.assertFalse(result[key])

    def test_zero_capacity_preserves_original_formula(self):
        parts, model = self.inputs()
        for p in parts:
            p['conditional_action_search']['capacity_undecided_component_decisions'] = 0
        result = self.run_case(parts, model)
        self.assertTrue(result['counts_and_capacity_semantics']['conditional_full_legal_action_search_and_declared_gap_verified'])
        self.assertFalse(result['teacher_prerequisite_qualified'])

    def test_partial_cohort_rejected(self):
        parts, model = self.inputs()
        with self.assertRaises(AssertionError):
            self.run_case(parts[:-1], model)

    def test_negative_aggregate_capacity_rejected(self):
        parts, model = self.inputs()
        for p in parts:
            p['conditional_action_search']['capacity_undecided_component_decisions'] = -1
        with self.assertRaises(ValueError):
            self.run_case(parts, model)

    def test_old_model_substitution_rejected(self):
        parts, model = self.inputs()
        model['original_model_sha256'] = model['final_model_sha256']
        with self.assertRaises(ValueError):
            self.run_case(parts, model)

    def test_performance_promotion_rejected(self):
        parts, model = self.inputs()
        model['paper_performance_complete'] = True
        with self.assertRaises(AssertionError):
            self.run_case(parts, model)

    def test_original_source_tamper_rejected(self):
        with self.assertRaises(AssertionError):
            target.original_protocol(b'changed')
        with self.assertRaises(AssertionError):
            target.original_final_statement(self.driver+b'\n', self.driver_sha)


if __name__ == '__main__':
    assert sys.platform == 'linux' and not sys.flags.optimize
    unittest.main()
