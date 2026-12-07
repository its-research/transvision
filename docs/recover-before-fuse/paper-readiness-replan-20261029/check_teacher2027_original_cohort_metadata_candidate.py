"""Unexecuted Linux synthetic controls; no real reports, DB, model or oracle."""
import copy
from pathlib import Path
import sys
import unittest
import teacher2027_original_cohort_metadata_candidate as target

SOURCE = Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher2027-prerequisite-format-audit-20261103/original-prerequisites.py')


def fixture():
    parts, expected = [], []
    for i in range(46):
        sid, events = '%04d' % i, 7400 if i == 0 else 1
        db = ('%064x' % (i + 1))
        s = dict(events=events, database_sha256=db, atol=1e-8, rtol=1e-8,
                 strict_explicit_residual_partition_pass=True,
                 declared_fixed_support_coverage_pass=True,
                 all_padded_mass_arithmetic_independently_verified=True,
                 output_class_recoveries_verified=0)
        c = dict(events=events, observations=1,
                 raw_observation_bytes_and_scalar_columns_verified=True,
                 all_cumulative_raw_factor_commit_digests_verified=True,
                 all_admitted_information_and_arrivals_before_decision=True,
                 no_old_factor_rescore=True)
        fresh = dict(events=events, database_sha256=db, atol=1e-8, rtol=1e-8,
                     stored_states_and_chosen_outputs_checked=True, states=1, predictions=1)
        action = dict(events=events, database_sha256=db, atol=1e-8, rtol=1e-8,
                      capacity_undecided_counted_as_optimal=False,
                      all_selected_actions_raw_support_legal=True,
                      bounded_search_gap_and_shared_budget_verified=True,
                      action_domain_not_restricted_to_retained_posterior=True,
                      own_selected_state_export_verified=True,
                      capacity_undecided_component_decisions=1,
                      actions_outside_retained_classes=0, incomplete_component_searches=1)
        context = dict(events=events, database_sha256=db, atol=1e-8, rtol=1e-8,
                       all_203_features_and_world_state_values_bound_to_raw_cache=True,
                       all_contexts_bound_to_exact_first_arrival_history=True,
                       complete_original_sequence=True, GT_read=False, test_read=False,
                       checkpoint_sha256='a'*64, final_model_sha256='b'*64,
                       full_NN_numeric_completion_sha256='c'*64, model_total_rows=46, rows=1)
        parts.append(dict(sequence_id=sid, database_sha256=db, structure=s,
                          causal=c, fresh_state=fresh, conditional_action_search=action,
                          runtime_raw_cache203_context=context))
        expected.append(dict(sequence_id=sid, events=events, nodes=1, database_sha256=db))
    return parts, expected


class SyntheticProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = staticmethod(target.original_cohort(target.pinned(SOURCE, target.ORIGINAL_SHA)))

    def test_positive_keeps_capacity_and_nonacceptance_boundary(self):
        result = target.inspect_parts(self.check, *fixture())
        self.assertEqual(result['counts']['capacity_undecided_component_decisions'], 46)
        self.assertFalse(result['teacher_prerequisite_qualified'])
        self.assertFalse(result['ledger_modified'])
        self.assertFalse(result['acceptance_receipt_created'])

    def test_original_source_tamper_rejected(self):
        with self.assertRaises(AssertionError):
            target.original_cohort(b'changed')

    def test_duplicate_rejected(self):
        parts, expected = fixture()
        parts[1] = copy.deepcopy(parts[0])
        with self.assertRaises((ValueError, AssertionError)):
            target.inspect_parts(self.check, parts, expected)

    def test_scientific_and_scope_tampering_rejected(self):
        mutations = (
            ('structure', 'strict_explicit_residual_partition_pass', False),
            ('causal', 'observations', 2),
            ('causal', 'no_old_factor_rescore', False),
            ('fresh_state', 'stored_states_and_chosen_outputs_checked', False),
            ('fresh_state', 'events', 1),
            ('fresh_state', 'atol', 1e-4),
            ('conditional_action_search', 'capacity_undecided_counted_as_optimal', True),
            ('conditional_action_search', 'own_selected_state_export_verified', False),
            ('runtime_raw_cache203_context', 'GT_read', True),
            ('runtime_raw_cache203_context', 'test_read', True),
            ('runtime_raw_cache203_context', 'database_sha256', 'wrong'),
            ('runtime_raw_cache203_context', 'model_total_rows', 47),
            ('runtime_raw_cache203_context', 'checkpoint_sha256', 'wrong'))
        for stage, key, value in mutations:
            with self.subTest(stage=stage, key=key):
                parts, expected = fixture()
                parts[0][stage][key] = value
                with self.assertRaises((ValueError, AssertionError, KeyError)):
                    target.inspect_parts(self.check, parts, expected)

    def test_missing_stage_rejected(self):
        parts, expected = fixture()
        del parts[0]['fresh_state']
        with self.assertRaises(KeyError):
            target.inspect_parts(self.check, parts, expected)

    def test_independent_expected_DB_tamper_rejected(self):
        parts, expected = fixture()
        expected[0]['database_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            target.inspect_parts(self.check, parts, expected)

    def test_negative_count_rejected(self):
        parts, expected = fixture()
        parts[0]['fresh_state']['states'] = -1
        with self.assertRaises(AssertionError):
            target.inspect_parts(self.check, parts, expected)


if __name__ == '__main__':
    assert sys.platform == 'linux' and not sys.flags.optimize
    unittest.main()
