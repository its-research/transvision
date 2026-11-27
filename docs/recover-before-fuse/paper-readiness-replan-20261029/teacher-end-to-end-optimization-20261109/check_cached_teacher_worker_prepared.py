"""Synthetic adapter protocol controls; no real oracle/source admission proof."""
import hashlib
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cached_teacher_worker_prepared as worker
from source_bound_witness_cache_candidate import WitnessCache


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def require(value, message):
    if not value:
        raise ValueError(message)


class Controls(unittest.TestCase):
    def setUp(self):
        self.identity = [1]
        self.calls = []
        self.loads = []
        self.raw = canonical({'sequence_id': '0087', 'value': [4]})
        self.key = hashlib.sha256(self.raw).hexdigest()
        def numerical(record, context, config, load):
            self.calls.append(record)
            a = load(self.key)
            a['value'][0] = 999
            b = load(self.key)
            return {'synthetic': b['value'][0]}
        self.numeric = SimpleNamespace(verify_candidate=numerical)
        worker._POOL = SimpleNamespace(
            _WORKER=(self.numeric, None, None, 'synthetic', 1, '0087'),
            identity=lambda _: self.identity[0], require=require,
            canonical=canonical, NUMERIC_SHA='synthetic-source-not-real-qualification')
        def load(key):
            self.loads.append(key)
            return self.raw, len(self.raw)
        worker._CACHE = WitnessCache(sequence='0087', identity=lambda: self.identity[0],
            expected_identity=1, load_bytes=load, canonical=canonical, capacity_bytes=4096)
        self.record = {'probe_witness': {'before_sha256': self.key, 'after_sha256': self.key}}

    def tearDown(self):
        worker._POOL = worker._CACHE = None

    def job(self):
        fields = [0, self.record, {'context': 1}, {'config': 2}]
        return (*fields, hashlib.sha256(canonical(fields)).hexdigest())

    def test_every_candidate_recomputed(self):
        a = worker.verify_one(self.job())
        b = worker.verify_one(self.job())
        self.assertEqual(a, b)
        self.assertEqual(a['result'], {'synthetic': 4})
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.loads), 1)
        self.assertEqual(set(a), {'index', 'input_sha256', 'numeric_source_sha256', 'witness_refs', 'result'})
        self.assertEqual(a['witness_refs'], [self.key])

    def test_input_tampering_rejected_before_numerics(self):
        job = list(self.job()); job[2] = {'context': 9}
        with self.assertRaises(ValueError): worker.verify_one(job)
        self.assertEqual(self.calls, [])

    def test_missing_reference_rejected(self):
        self.numeric.verify_candidate = lambda *args: {'synthetic': 4}
        with self.assertRaises(ValueError): worker.verify_one(self.job())

    def test_numeric_exception_propagates(self):
        def fail(*args): raise ArithmeticError('synthetic numerical failure')
        self.numeric.verify_candidate = fail
        with self.assertRaises(ArithmeticError): worker.verify_one(self.job())

    def test_database_change_before_call(self):
        self.identity[0] = 2
        with self.assertRaises(ValueError): worker.verify_one(self.job())
        self.assertEqual(self.calls, [])

    def test_database_change_after_call(self):
        original = self.numeric.verify_candidate
        def changed(*args):
            result = original(*args); self.identity[0] = 2; return result
        self.numeric.verify_candidate = changed
        with self.assertRaises(ValueError): worker.verify_one(self.job())

    def test_uninitialized_rejected(self):
        worker._CACHE = None
        with self.assertRaises(ValueError): worker.verify_one(self.job())

    def test_source_digest_rejected(self):
        # This test checks the rejection path only, not real-source acceptance.
        with patch.object(worker.importlib, 'import_module', return_value=SimpleNamespace(__file__=__file__)):
            with self.assertRaises(ValueError): worker.pinned_module('synthetic', '0' * 64)


if __name__ == '__main__':
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux with assertions required; no Mac computation')
    unittest.main()
