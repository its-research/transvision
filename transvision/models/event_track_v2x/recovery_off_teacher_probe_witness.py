"""Preserve rolled-back probe states for the restricted-history teacher."""
from .exclusive_teacher_probe_witness import ExclusiveWitnessTeacher
from .recovery_off_allocation import RecoveryOffTeacher, SCOPE, decision_bound


class RecoveryOffWitnessTeacher(ExclusiveWitnessTeacher, RecoveryOffTeacher):
    SCHEMA = 'persistent_exclusive_recovery_off_teacher_raw_probe_witness_v1'

    def _snapshot(self, kernel):
        return dict(super()._snapshot(kernel), history_clauses=kernel.restriction.clauses)

    def _probe_after_bound(self, kernel, scope, fallback):
        return decision_bound(kernel, kernel._mass(), scope, fallback)['risk_bound']

    def _probe_uncached(self, record, state):
        result = super()._probe_uncached(record, state)
        evidence = result['probe_witness']
        evidence['fallback_handle'] = state['contexts'][record['component']]['fallback']
        result['model_bound_scope'] = SCOPE
        return result
