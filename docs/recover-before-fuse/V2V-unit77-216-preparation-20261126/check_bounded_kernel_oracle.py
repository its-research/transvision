"""Synthetic controls only: no NumPy, real database or numerical oracle import."""
import gc
import tempfile
from pathlib import Path
import unittest
import weakref
from bounded_kernel_oracle import ComponentCache, patched_tree, load_memory_bounded_oracle, RESERVED

SOURCE = '''from collections import OrderedDict
def verify_database(order):
    kernels = OrderedDict()
    constructed = []
    def kernel(c):
        if c not in kernels:
            constructed.append(c)
            kernels[c] = {'value': c * 17}
            if len(kernels) > 32:
                kernels.popitem(last=False)
        kernels.move_to_end(c)
        return kernels[c]
    values = []
    for c in order:
        assert c >= 0
        values.append(kernel(c)['value'])
    return values, constructed
'''


class Controls(unittest.TestCase):
    def test_capacity_and_eviction(self):
        stats = {}; cache = ComponentCache(stats)
        for i in range(20):
            cache[i] = i
            self.assertLessEqual(len(cache), 2)
        self.assertEqual(list(cache), [18, 19])
        self.assertEqual(stats['evictions'], 18)

    def test_recency_order(self):
        cache = ComponentCache({});cache[1] = 1;cache[2] = 2
        cache.move_to_end(1);cache[3] = 3
        self.assertEqual(list(cache), [1, 3])

    def test_replacement_not_extra_insertion(self):
        stats = {};cache = ComponentCache(stats);cache[1] = 1;cache[1] = 2
        self.assertEqual(cache[1], 2)
        self.assertEqual(stats['insertions'], 1)

    def test_evicted_object_released(self):
        class Payload: pass
        stats = {};cache = ComponentCache(stats);value = Payload();ref = weakref.ref(value)
        cache[1] = value;del value;cache[2] = Payload();cache[3] = Payload();gc.collect()
        self.assertIsNone(ref())

    def test_missing_key_preserved(self):
        with self.assertRaises(KeyError):
            ComponentCache({})[9]

    def test_full_synthetic_result_and_reload(self):
        original = {};candidate = {RESERVED: lambda: ComponentCache({})}
        exec(compile(SOURCE, 'synthetic', 'exec'), original)
        exec(patched_tree(SOURCE, 'synthetic'), candidate)
        order = [1, 2, 3, 1, 4, 2, 1]
        expected, old_builds = original['verify_database'](order)
        actual, new_builds = candidate['verify_database'](order)
        self.assertEqual(actual, expected)
        self.assertGreater(len(new_builds), len(old_builds))

    def test_assertion_preserved(self):
        candidate = {RESERVED: lambda: ComponentCache({})}
        exec(patched_tree(SOURCE, 'synthetic'), candidate)
        with self.assertRaises(AssertionError): candidate['verify_database']([-1])

    def test_reserved_name_rejected(self):
        with self.assertRaises(ValueError): patched_tree(SOURCE + '\n' + RESERVED + '=1', 'x')

    def test_missing_function_rejected(self):
        with self.assertRaises(ValueError): patched_tree(SOURCE.replace('def verify_database', 'def other'), 'x')

    def test_changed_constructor_rejected(self):
        with self.assertRaises(ValueError): patched_tree(SOURCE.replace('kernels = OrderedDict()', 'kernels = dict()'), 'x')

    def test_constructor_arguments_rejected(self):
        with self.assertRaises(ValueError): patched_tree(SOURCE.replace('kernels = OrderedDict()', 'kernels = OrderedDict(a=1)'), 'x')

    def test_duplicate_assignment_rejected(self):
        with self.assertRaises(ValueError): patched_tree(SOURCE.replace('    constructed = []', '    kernels = OrderedDict()\n    constructed = []'), 'x')

    def test_unbound_oracle_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.py';path.write_text(SOURCE)
            with self.assertRaises(ValueError): load_memory_bounded_oracle(path)


if __name__ == '__main__':
    unittest.main()
