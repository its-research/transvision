"""Unexecuted synthetic controls. No pool, SQLite, numeric source or model load."""
import hashlib
import json
from types import SimpleNamespace
import unittest

import check_original0087_spawn_read_once as control


class Protocol(unittest.TestCase):
    def setUp(self):
        self.previous = control._POOL, control._BARRIER
        self.raw = b'{"sequence_id":"0087"}'
        self.key = hashlib.sha256(self.raw).hexdigest()
        numeric = SimpleNamespace(canonical=lambda x: json.dumps(
            x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
        reader = SimpleNamespace(decode=lambda db, key: self.raw)
        self.identities = [(1, 2, 3, 4, 5), (1, 2, 3, 4, 5)]
        control._POOL = SimpleNamespace(
            _WORKER=(numeric, reader, object(), 'synthetic-not-a-file', (1, 2, 3, 4, 5), '0087'),
            identity=lambda path: self.identities.pop(0))
        control._BARRIER = SimpleNamespace(wait=lambda **kwargs: None)

    def tearDown(self):
        control._POOL, control._BARRIER = self.previous

    def run_partition(self):
        return control.read_partition([(self.key, len(self.raw))])

    def test_valid_full_bytes_and_refs(self):
        result = self.run_partition()
        self.assertEqual(result['checked'], [[self.key, len(self.raw)]])
        self.assertFalse(result['CPU_includes_initialization'])

    def test_wrong_length_rejected(self):
        with self.assertRaises(ValueError):
            control.read_partition([(self.key, len(self.raw) + 1)])

    def test_wrong_SHA_rejected(self):
        with self.assertRaises(ValueError):
            control.read_partition([('0' * 64, len(self.raw))])

    def test_noncanonical_bytes_rejected(self):
        self.raw = b'{ "sequence_id": "0087" }'
        self.key = hashlib.sha256(self.raw).hexdigest()
        with self.assertRaises(ValueError):
            self.run_partition()

    def test_other_sequence_rejected(self):
        self.raw = b'{"sequence_id":"0080"}'
        self.key = hashlib.sha256(self.raw).hexdigest()
        with self.assertRaises(ValueError):
            self.run_partition()

    def test_before_identity_changed_rejected(self):
        self.identities[0] = (1, 2, 0, 4, 5)
        with self.assertRaises(ValueError):
            self.run_partition()

    def test_after_identity_changed_rejected(self):
        self.identities[1] = (1, 2, 0, 4, 5)
        with self.assertRaises(ValueError):
            self.run_partition()


if __name__ == '__main__':
    unittest.main(verbosity=2)
