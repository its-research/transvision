"""Synthetic protocol tests only; production SHA pins are replaced in tests.

No real oracle, database, model, ClearML or live-task access. Linux only.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import verify_0008_numerical_reports as candidate


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class SyntheticReports(unittest.TestCase):
    def setUp(self):
        if sys.platform != 'linux':
            raise RuntimeError('tests must run on112/Linux, never on Mac')
        self.tmp = tempfile.TemporaryDirectory(prefix='rbf0008-report-synthetic-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.job = self.root / 'job'
        self.v = self.root / 'verification'
        self.job.mkdir()
        self.v.mkdir()
        self.cp = self.job / 'first0008-complete-cache-candidate-contract.json'
        self.cp.write_text(json.dumps({'sequence_id': '0008', 'seed': 1337, 'expected_events': 196}))
        files = [{'name': self.cp.name, 'bytes': self.cp.stat().st_size,
                  'sha256': digest(self.cp.read_bytes())}]
        for i in range(18):
            f = self.job / ('synthetic-' + str(i))
            f.write_bytes(('synthetic' + str(i)).encode())
            files.append({'name': f.name, 'bytes': f.stat().st_size, 'sha256': digest(f.read_bytes())})
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({'sequence': '0008', 'seed': 1337, 'files': files}))
        self.postcheck = self.root / 'synthetic_postcheck.py'
        self.postcheck.write_text("COMMON={'synthetic_origin':'required'}\ndef original_postconditions(n):\n if n['synthetic_original_gate'] is not True: raise ValueError('original gate')\n return {'synthetic_only':True}\n")
        context = {'complete_original_sequence': True, 'sequence_id': '0008',
                   'seed': 1337, 'synthetic_origin': 'required', 'atol': 1e-8, 'rtol': 1e-8}
        numeric = {key: {'atol': 1e-8, 'rtol': 1e-8}
                   for key in ['structure', 'fresh_state', 'action', 'targets']}
        numeric.update(runtime_raw_cache203_context=context, causal={'observations': 10579},
                       synthetic_original_gate=True)
        numeric['targets'].update(events=196, labels=123)
        self.report = {'unchanged_six_oracles_complete': True, 'sequence_id': '0008',
                       'seed': 1337, 'original_database_sha256': candidate.RAW_SHA,
                       'compact_database_sha256': candidate.COMPACT_SHA, 'numeric': numeric,
                       'contract_sha256': digest(self.cp.read_bytes())}
        self.storage = {'all_raw_witness_SHA_pass': True, 'witnesses': 18915, 'typed_tables': 574}
        self.factor = {'sequence': '0008', 'original_database_SHA': candidate.RAW_SHA,
                       'factor_report': {'rows': 10579, 'atol': 1e-4, 'rtol': 1e-4}}
        self.terminal = {'status': 'completed', 'sequence_numeric_passed': True,
                         'verified_scratch_released': True,
                         'contract_sha256': digest(self.cp.read_bytes())}
        self.pins = {'CONTRACT_SHA': digest(self.cp.read_bytes()),
                     'MANIFEST_SHA': digest(self.manifest.read_bytes()),
                     'POSTCHECK_SHA': digest(self.postcheck.read_bytes())}
        self.flush()

    def flush(self):
        for name, obj in [('sequence-numeric-result.json', self.report),
                          ('independent-storage.json', self.storage),
                          ('original-factors.json', self.factor)]:
            (self.v / name).write_text(json.dumps(obj))
        self.terminal['numeric_result_sha256'] = digest((self.v / 'sequence-numeric-result.json').read_bytes())
        self.terminal['independent_storage_sha256'] = digest((self.v / 'independent-storage.json').read_bytes())
        (self.v / 'terminal.json').write_text(json.dumps(self.terminal))

    def verify(self):
        with patch.multiple(candidate, **self.pins):
            return candidate.verify_reports(self.job, self.v, self.manifest, self.postcheck)

    def test_positive_scope_boundary(self):
        proof = self.verify()
        self.assertTrue(proof['original_six_numeric_reports_passed'])
        for key in ['final_sequence_acceptance', 'full46_accepted',
                    'task_identity_verified_by_this_module',
                    'original_seven_current_SHA_verified_by_this_module',
                    'registered_artifacts_complete_readback_by_this_module',
                    'numerical_oracle_executed']:
            self.assertIs(proof[key], False)
        self.assertNotIn('actual_SSH_exit_code', proof)
        self.assertNotIn('actual_container_exit_code', proof)

    def test_report_rejections(self):
        mutations = [
            ('sequence', lambda: self.report.update(sequence_id='0094')),
            ('seed', lambda: self.report.update(seed=2027)),
            ('event_count', lambda: self.report['numeric']['targets'].update(events=195)),
            ('observation_count', lambda: self.report['numeric']['causal'].update(observations=10578)),
            ('semantic_tolerance', lambda: self.report['numeric']['fresh_state'].update(atol=1e-7)),
            ('context', lambda: self.report['numeric']['runtime_raw_cache203_context'].update(synthetic_origin='other')),
            ('original_postcondition', lambda: self.report['numeric'].update(synthetic_original_gate=False)),
            ('database', lambda: self.report.update(original_database_sha256='0' * 64)),
            ('incomplete_six', lambda: self.report.update(unchanged_six_oracles_complete=False)),
            ('storage_coverage', lambda: self.storage.update(witnesses=18914)),
            ('factor_count', lambda: self.factor['factor_report'].update(rows=10578)),
            ('factor_tolerance', lambda: self.factor['factor_report'].update(rtol=1e-3)),
            ('failed_terminal', lambda: self.terminal.update(status='failed')),
            ('scratch_not_released', lambda: self.terminal.update(verified_scratch_released=False)),
        ]
        original = copy.deepcopy((self.report, self.storage, self.factor, self.terminal))
        for label, mutate in mutations:
            with self.subTest(label=label):
                self.report, self.storage, self.factor, self.terminal = copy.deepcopy(original)
                mutate()
                self.flush()
                with self.assertRaises(ValueError):
                    self.verify()

    def test_stage_tamper(self):
        (self.job / 'synthetic-0').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.verify()

    def test_postcheck_tamper(self):
        self.postcheck.write_text('raise RuntimeError("must not import")')
        with self.assertRaises(ValueError):
            self.verify()

    def test_report_unsealed(self):
        (self.v / 'sequence-numeric-result.json').write_text('{}')
        with self.assertRaises(ValueError):
            self.verify()

    def test_symlink_stage(self):
        f = self.job / 'synthetic-0'
        preserved = self.root / 'preserved'
        f.rename(preserved)
        f.symlink_to(preserved)
        with self.assertRaises(ValueError):
            self.verify()


if __name__ == '__main__':
    unittest.main(verbosity=2)
