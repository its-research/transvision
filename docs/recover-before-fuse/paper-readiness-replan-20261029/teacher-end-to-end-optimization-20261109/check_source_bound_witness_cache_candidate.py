"""Synthetic controls only; run on Linux, never scientific acceptance."""
import hashlib
import json
import sys
import unittest
from source_bound_witness_cache_candidate import WitnessCache


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


class Controls(unittest.TestCase):
    def fixture(self, capacity=4096):
        state = [1]
        raw = canonical({'sequence_id': '0087', 'rows': [[1, 2]]})
        key = hashlib.sha256(raw).hexdigest()
        loads = []
        def loader(k):
            loads.append(k)
            return raw, len(raw)
        cache = WitnessCache(sequence='0087', identity=lambda: state[0],
                             expected_identity=1, load_bytes=loader,
                             canonical=canonical, capacity_bytes=capacity)
        return cache, state, key, raw, loads

    def test_fresh_objects_and_complete_refs(self):
        c, _, k, _, loads = self.fixture()
        a, b = set(), set()
        first = c.get(k, a)
        first['rows'][0][0] = 999
        self.assertEqual(c.get(k, b)['rows'], [[1, 2]])
        self.assertEqual(a, {k})
        self.assertEqual(b, {k})
        self.assertEqual(len(loads), 1)
        self.assertEqual(c.observation()['hits'], 1)

    def test_changed_identity_rejects_hit(self):
        c, state, k, _, _ = self.fixture()
        c.get(k, set()); state[0] = 2
        with self.assertRaises(ValueError): c.get(k, set())
        state[0] = 1
        with self.assertRaises(ValueError): c.get(k, set())

    def test_tampered_bytes(self):
        c, _, k, raw, _ = self.fixture()
        c.load_bytes = lambda _: (raw + b' ', len(raw) + 1)
        with self.assertRaises(ValueError): c.get(k, set())

    def test_wrong_length(self):
        c, _, k, raw, _ = self.fixture()
        c.load_bytes = lambda _: (raw, len(raw) - 1)
        with self.assertRaises(ValueError): c.get(k, set())

    def test_wrong_sequence(self):
        c, _, _, _, _ = self.fixture()
        raw = canonical({'sequence_id': '0094'})
        c.load_bytes = lambda _: (raw, len(raw))
        with self.assertRaises(ValueError): c.get(hashlib.sha256(raw).hexdigest(), set())

    def test_noncanonical(self):
        c, _, _, raw, _ = self.fixture()
        raw += b'\n'
        c.load_bytes = lambda _: (raw, len(raw))
        with self.assertRaises(ValueError): c.get(hashlib.sha256(raw).hexdigest(), set())

    def test_oversized_not_cached(self):
        c, _, k, _, loads = self.fixture(1)
        c.get(k, set()); c.get(k, set())
        self.assertEqual(len(loads), 2)
        self.assertEqual(c.observation()['cached_bytes'], 0)

    def test_eviction_revalidates(self):
        c, _, k, raw, loads = self.fixture()
        other = canonical({'sequence_id': '0087', 'rows': [[3, 4]]})
        k2 = hashlib.sha256(other).hexdigest()
        c.capacity = len(raw)
        def loader(key):
            loads.append(key)
            value = raw if key == k else other
            return value, len(value)
        c.load_bytes = loader
        c.get(k, set()); c.get(k2, set()); c.get(k, set())
        self.assertEqual(len(loads), 3)
        self.assertEqual(c.observation()['evictions'], 2)

    def test_change_during_read(self):
        c, state, k, raw, _ = self.fixture()
        def loader(_):
            state[0] = 2
            return raw, len(raw)
        c.load_bytes = loader
        with self.assertRaises(ValueError): c.get(k, set())
        self.assertEqual(c.entries, {})


if __name__ == '__main__':
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux with assertions required; never run on Mac')
    unittest.main()
