"""Linux-only synthetic protocol controls; no model or numerical oracle calls."""
import copy
import importlib.util
import platform
from pathlib import Path
from types import SimpleNamespace
import unittest


class Ready:
    def __init__(self, value):
        self.value = value

    def result(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class Executor:
    def __init__(self, mutate=None):
        self.mutate = mutate

    def submit(self, function, job):
        index, record, context, config, digest = job
        value = dict(index=index, input_sha256=digest,
                     numeric_source_sha256=pool.NUMERIC_SHA,
                     witness_refs=sorted(set(record['probe_witness'].values())),
                     result=dict(marker=record['marker']))
        return Ready(self.mutate(value) if self.mutate else value)


def fixture(mutate=None):
    records = [dict(marker=i, probe_witness=dict(before_sha256=str(i),
                                               after_sha256=str(i + 1)))
               for i in range(3)]
    owner = SimpleNamespace(poisoned=False, active=None, worker_refs=set(),
                            executor=Executor(mutate))
    return owner, records


class Protocol(unittest.TestCase):
    def test_bounded_submission_preserves_all_results(self):
        owner,records=fixture();owner.submission_window=1
        with pool.OrderedSelection(owner,records,{}, {}) as s:
            self.assertEqual(s.submitted,1)
            actual=[]
            for r in records:
                self.assertLessEqual(len(s.jobs),1)
                actual.append(s.result(r)['marker'])
            self.assertEqual(actual,[0,1,2])
            self.assertEqual(s.submitted,3)
            self.assertEqual(s.jobs,{})

    def test_context_snapshot_detached_from_caller(self):
        owner,records=fixture();owner.submission_window=1
        context={'nested':[1]};config={'nested':[2]}
        with pool.OrderedSelection(owner,records,context,config) as s:
            context['nested'].append(99);config['nested'].append(99)
            self.assertEqual(s.context,{'nested':[1]})
            self.assertEqual(s.config,{'nested':[2]})
            for r in records:s.result(r)

    def test_original_order_and_reference_union(self):
        owner, records = fixture()
        with pool.OrderedSelection(owner, records, {}, {}) as selection:
            self.assertEqual([selection.result(r)['marker'] for r in records],
                             [0, 1, 2])
        self.assertFalse(owner.poisoned)
        self.assertIsNone(owner.active)
        self.assertEqual(owner.worker_refs, {'0', '1', '2', '3'})

    def test_order_violation_poisoned(self):
        owner, records = fixture()
        with self.assertRaises(ValueError):
            with pool.OrderedSelection(owner, records, {}, {}) as selection:
                selection.result(records[1])
        self.assertTrue(owner.poisoned)
        self.assertIsNone(owner.active)

    def test_original_input_mutation_rejected(self):
        owner, records = fixture()
        with self.assertRaises(ValueError):
            with pool.OrderedSelection(owner, records, {}, {}) as selection:
                records[0]['marker'] = 99
                selection.result(records[0])
        self.assertTrue(owner.poisoned)

    def test_worker_envelope_tampering(self):
        mutations = [lambda r: dict(r, index=1),
                     lambda r: dict(r, index=False),
                     lambda r: dict(r, input_sha256='wrong'),
                     lambda r: dict(r, numeric_source_sha256='wrong'),
                     lambda r: dict(r, witness_refs=[]),
                     lambda r: dict(r, unexpected=True)]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                owner, records = fixture(mutate)
                with self.assertRaises(ValueError):
                    with pool.OrderedSelection(owner, records, {}, {}) as s:
                        s.result(records[0])
                self.assertTrue(owner.poisoned)

    def test_unconsumed_selection_and_failure_propagation(self):
        owner, records = fixture()
        with self.assertRaises(ValueError):
            with pool.OrderedSelection(owner, records, {}, {}) as s:
                s.result(records[0])
        self.assertTrue(owner.poisoned)
        self.assertIsNone(owner.active)
        owner, records = fixture(lambda row: RuntimeError('worker failed'))
        with self.assertRaises(RuntimeError):
            with pool.OrderedSelection(owner, records, {}, {}) as s:
                s.result(records[0])
        self.assertTrue(owner.poisoned)

    def test_overlapping_selections_rejected(self):
        owner, records = fixture()
        with pool.OrderedSelection(owner, records, {}, {}) as s:
            with self.assertRaises(ValueError):
                pool.OrderedSelection(owner, records, {}, {})
            for r in records:
                s.result(r)


if __name__ == '__main__':
    if platform.system() != 'Linux':
        raise RuntimeError('Do not run these controls on Mac')
    path = Path(__file__).with_name('ordered_teacher_candidate_pool.py')
    spec = importlib.util.spec_from_file_location('candidate_pool', path)
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    unittest.main()
