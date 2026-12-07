"""Unexecuted synthetic metadata-only controls; no model/oracle imports."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import teacher2027_source_gate_namespace_candidate as target

FROZEN = Path('/home/lbin/rbf-mainforest-reference-alias-package-preparation-20261102/job/frozen') / target.NAME


class SourceProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = (FROZEN/'source-freeze.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == target.FREEZE_SHA
        freeze = json.loads(raw)
        cls.binding = (FROZEN/'rbf_final_refit_forest_binding.py').read_bytes()
        cls.common = (FROZEN/'rbf_nested_seen_val_v2_common.py').read_bytes()
        cls.bp = freeze['sources']['rbf_final_refit_forest_binding.py']
        cls.cp = freeze['sources']['rbf_nested_seen_val_v2_common.py']

    def fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        sources = {'rbf_final_refit_forest_binding.py': self.binding,
                   'rbf_nested_seen_val_v2_common.py': self.common,
                   'final_cache203.py': b'synthetic cache',
                   'accept_final_refit_cohort.py': b'synthetic driver',
                   'source-control.json': b'{}'}
        for name, raw in sources.items():
            (root/name).write_bytes(raw)
        outside = root/'synthetic-external.txt'
        outside.write_bytes(b'synthetic outside')
        freeze = dict(kind='rbf_final_refit_full_forest_independent_CPU_source_v1',
                      sources={n: hashlib.sha256(b).hexdigest() for n, b in sources.items()},
                      unchanged_independent_sources=[dict(path=str(outside), sha256=hashlib.sha256(outside.read_bytes()).hexdigest())])
        (root/'source-freeze.json').write_text(json.dumps(freeze))
        gate = target.original_functions(self.binding, self.bp, self.common, self.cp,
                                         root/'rbf_final_refit_forest_binding.py')
        return root, outside, gate

    def test_positive_original_function(self):
        root, _, gate = self.fixture()
        result = gate()
        self.assertEqual(result['driver_freeze_sha256'], hashlib.sha256((root/'source-freeze.json').read_bytes()).hexdigest())

    def test_internal_source_mutation_rejected(self):
        root, _, gate = self.fixture()
        (root/'final_cache203.py').write_bytes(b'changed')
        with self.assertRaises(AssertionError):
            gate()

    def test_external_source_mutation_rejected(self):
        _, outside, gate = self.fixture()
        outside.write_bytes(b'changed')
        with self.assertRaises(AssertionError):
            gate()

    def test_external_source_absence_rejected(self):
        _, outside, gate = self.fixture()
        outside.unlink()  # Own synthetic fixture only.
        with self.assertRaises(FileNotFoundError):
            gate()

    def test_wrong_kind_rejected(self):
        root, _, gate = self.fixture()
        p = root/'source-freeze.json'
        v = json.loads(p.read_bytes())
        v['kind'] = 'wrong'
        p.write_text(json.dumps(v))
        with self.assertRaises(AssertionError):
            gate()

    def test_binding_body_tamper_rejected(self):
        with self.assertRaises(AssertionError):
            target.original_functions(self.binding+b'\n', self.bp, self.common, self.cp, FROZEN/'rbf_final_refit_forest_binding.py')

    def test_hash_helper_body_tamper_rejected(self):
        with self.assertRaises(AssertionError):
            target.original_functions(self.binding, self.bp, self.common+b'\n', self.cp, FROZEN/'rbf_final_refit_forest_binding.py')


if __name__ == '__main__':
    assert sys.platform == 'linux' and not sys.flags.optimize
    unittest.main()
