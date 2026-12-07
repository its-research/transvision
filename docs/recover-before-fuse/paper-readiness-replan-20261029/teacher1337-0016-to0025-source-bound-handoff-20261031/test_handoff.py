"""Software controls only; fixtures never claim numerical qualification."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('handoff', HERE / 'check_handoff.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


class HandoffControls(unittest.TestCase):
    def setUp(self):
        ready = json.loads((HERE / 'readiness.json').read_bytes())
        self.values = {k: json.loads(h.read_pin(v)) for k, v in ready['inputs'].items() if k != 'postconditions'}
        self.manifest = json.loads(h.read_pin(self.values['next_preparation']['manifest']))
        self.proof = dict(sequence='0016', seed=1337, events=143, factor_rows=3469,
                          actual_container_exit_code=0, actual_SSH_exit_code=0, contract_SHA='fixture-sha',
                          semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
                          original_factor_report=dict(rows=3469, atol=1e-4, rtol=1e-4))
        for k in ('all_small_outputs_and_source_SHA_read_back', 'source_gzip_full_SHA_reread_on112',
                  'registered_original_archive_size_SHA_refreshed', 'all7_original_source_members_current_SHA_reread',
                  'original_six_numeric_oracles_passed', 'source_preserved'):
            self.proof[k] = True
        self.observation = dict(container_identity=dict(Id=h.CID, Image=h.IMAGE),
                                state=dict(StartedAt=h.START, Status='exited', Running=False, ExitCode=0))
        self.report = dict(contract_sha256='fixture-sha', unchanged_six_oracles_complete=True,
                           sequence_id='0016', seed=1337, task_id=h.SOURCE, original_database_sha256='fixture-db',
                           numeric=dict(targets=dict(events=143), causal=dict(observations=3469)))
        self.factor = dict(sequence='0016', original_database_SHA='fixture-db',
                           factor_report=copy.deepcopy(self.proof['original_factor_report']))

    def authority(self):
        h.verify_authority(self.values['series'], self.values['accepted_prefix_index'],
                           self.values['next_preparation'], self.manifest)

    def predecessor(self):
        h.verify_predecessor(self.proof, self.observation, self.report, self.factor, 'fixture-sha')

    def test_real_grant_and_current_preparation(self):
        self.authority()

    def test_complete_synthetic_predecessor_structure(self):
        self.predecessor()

    def test_absent_human_authority(self):
        self.values['series']['approved'] = False
        with self.assertRaises(ValueError): self.authority()

    def test_missing_mandatory_prefix(self):
        self.values['accepted_prefix_index']['full_scoped_qualified_sequence_ids'].remove('0048')
        with self.assertRaises(ValueError): self.authority()

    def test_duplicate_attempt_permission(self):
        next(s for s in self.values['series']['slots'] if s['sequence'] == '0025')['execution_count'] = 2
        with self.assertRaises(ValueError): self.authority()

    def test_tolerance_changes(self):
        self.manifest['semantic_ATOL_RTOL'] = [1e-7, 1e-7]
        with self.assertRaises(ValueError): self.authority()

    def test_running_is_not_complete(self):
        self.observation['state'].update(Status='running', Running=True)
        with self.assertRaises(ValueError): self.predecessor()

    def test_failed_or_wrong_attempt(self):
        for key, value in [('ExitCode', 1), ('StartedAt', 'different-attempt')]:
            old = self.observation['state'][key]
            self.observation['state'][key] = value
            with self.assertRaises(ValueError): self.predecessor()
            self.observation['state'][key] = old

    def test_incomplete_full_readback(self):
        self.proof['all7_original_source_members_current_SHA_reread'] = False
        with self.assertRaises(ValueError): self.predecessor()

    def test_wrong_producer_or_sequence(self):
        for key, value in [('task_id', 'wrong'), ('sequence_id', '0037')]:
            old = self.report[key]
            self.report[key] = value
            with self.assertRaises(ValueError): self.predecessor()
            self.report[key] = old

    def test_partial_numeric_coverage(self):
        self.report['numeric']['targets']['events'] = 142
        with self.assertRaises(ValueError): self.predecessor()

    def test_factor_source_mismatch(self):
        self.factor['original_database_SHA'] = 'other'
        with self.assertRaises(ValueError): self.predecessor()

    def test_partial_factor_rows(self):
        self.factor['factor_report']['rows'] = self.proof['original_factor_report']['rows'] = 3468
        with self.assertRaises(ValueError): self.predecessor()

    def test_source_pin_tampering(self):
        pin = copy.deepcopy(json.loads((HERE / 'readiness.json').read_bytes())['inputs']['series'])
        pin['sha256'] = '0' * 64
        with self.assertRaises(ValueError): h.read_pin(pin)


if __name__ == '__main__':
    unittest.main()
