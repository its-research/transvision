"""Structural controls only; never call a real numerical oracle."""
import ast
import hashlib
import unittest
from unittest.mock import patch
import run_0008_ordered_overlay as target

SOURCE = b'''def execute(contract_path, expected_sha, output):
    assert contract_path is not None
    with transport:
        result = driver.verify_sequence(database, sealed['decoded_sha256'], refs, admission, progress)
        assert transport.open_count >= 6
    assert result['targets']['events'] == 196
    independent_original_factors(database, contract)
    return result
'''


class Controls(unittest.TestCase):
    def transform(self, raw):
        with patch.object(target, 'RUNNER_SHA', hashlib.sha256(raw).hexdigest()):
            return target.overlay_execute(raw)

    def test_round_trip_and_all_assertions(self):
        node = self.transform(SOURCE)
        self.assertEqual(sum(isinstance(n, ast.Assert) for n in ast.walk(node)), 3)
        self.assertEqual(sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id == '_ordered_sequence' for n in ast.walk(node)), 1)
        self.assertIn('independent_original_factors', ast.unparse(node))

    def test_wrong_source_sha(self):
        with self.assertRaises(ValueError): target.overlay_execute(SOURCE)

    def test_changed_numerical_arguments(self):
        with self.assertRaises(ValueError): self.transform(SOURCE.replace(b'refs, admission', b'other_refs, admission'))

    def test_two_driver_calls(self):
        raw = SOURCE + b'    result = driver.verify_sequence(database, sealed["decoded_sha256"], refs, admission, progress)\n'
        with self.assertRaises(ValueError): self.transform(raw)

    def test_missing_driver_call(self):
        with self.assertRaises(ValueError): self.transform(SOURCE.replace(b'driver.verify_sequence', b'driver.other'))

    def test_reserved_helper(self):
        with self.assertRaises(ValueError): self.transform(SOURCE + b'    _ordered_sequence = None\n')

    def test_missing_execute(self):
        with self.assertRaises(ValueError): self.transform(SOURCE.replace(b'def execute', b'def other'))

    def test_duplicate_execute(self):
        with self.assertRaises(ValueError): self.transform(SOURCE + SOURCE)


if __name__ == '__main__':
    unittest.main(verbosity=2)
