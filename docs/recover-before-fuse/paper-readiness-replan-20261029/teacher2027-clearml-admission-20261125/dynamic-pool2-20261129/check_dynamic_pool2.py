"""Linux synthetic controls; no frozen numeric import or real input access."""
import ast
from concurrent.futures import ProcessPoolExecutor
import copy
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from dynamic_slots import Slots, run_dynamic
import ordered_teacher_candidate_pool as pool
import ordered_teacher_trajectory_adapter as adapter


SYNTHETIC_BARRIER = None


def initialize_synthetic(barrier):
    global SYNTHETIC_BARRIER
    SYNTHETIC_BARRIER = barrier


def synthetic_child(number):
    SYNTHETIC_BARRIER.wait(timeout=15)
    return number, os.getpid()


class Ready:
    def __init__(self, value):
        self.value = value
    def result(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value
    def cancel(self):
        return False


class MockExecutor:
    def __init__(self, mutation=lambda row: row):
        self.jobs = []
        self.mutation = mutation
    def submit(self, function, job):
        self.jobs.append(job)
        index, record, ctx, cfg, digest = job
        return Ready(self.mutation(dict(index=index, input_sha256=digest,
            numeric_source_sha256=pool.NUMERIC_SHA,
            witness_refs=sorted(set(record['probe_witness'].values())),
            result=dict(value=record['value']))))


def owner(mutation=lambda row: row):
    records = [dict(value=i, probe_witness=dict(before_sha256='a'*64, after_sha256='b'*64)) for i in range(11)]
    return SimpleNamespace(poisoned=False, active=None, worker_refs=set(), submission_window=4,
                           executor=MockExecutor(mutation)), records


class Controls(unittest.TestCase):
    def test_excludes_accepted_and_live(self):
        s = Slots(['0001','0002','0003'], ['0001'], ['0002'])
        self.assertEqual(s.take(), '0003')
        self.assertIsNone(s.take())

    def test_four_slots_and_no_exit_only_refill(self):
        s = Slots(['0001','0002','0003','0004','0005'])
        for i in range(1,5): self.assertEqual(s.take(), '%04d'%i)
        s.exited('0001',0)
        self.assertIsNone(s.take())
        s.collected('0001',True)
        self.assertEqual(s.take(),'0005')

    def test_failed_exit_stops_refill_without_stopping_peers(self):
        s = Slots(['0001','0002','0003'])
        s.take(); s.take(); s.exited('0001',9)
        self.assertIsNone(s.take())
        self.assertEqual(s.running,{'0002'})

    def test_failed_collection_stops_refill(self):
        s = Slots(['0001','0002']); s.take(); s.exited('0001',0); s.collected('0001',False)
        self.assertIsNone(s.take())

    def test_duplicate_ids_and_conflicting_inventory_reject(self):
        for args in [(['0001','0001'],), (['0001'],['0001'],['0001']), (['../x'],)]:
            with self.assertRaises(ValueError): Slots(*args)

    def test_duplicate_collection_reject(self):
        s=Slots(['0001']);s.take();s.exited('0001',0);s.collected('0001',True)
        with self.assertRaises(ValueError): s.collected('0001',True)

    def test_unowned_exit_reject(self):
        with self.assertRaises(ValueError): Slots(['0001']).exited('0002',0)

    def test_actual_dynamic_refill_while_slow_peer_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            def command(sid, root):
                marker = str(Path(tmp)/'fifth-started')
                if sid == '0001':
                    text = ('import time; from pathlib import Path\n'
                            'deadline=time.monotonic()+15\n'
                            'while not Path(%r).exists() and time.monotonic()<deadline: time.sleep(.01)\n'
                            'assert Path(%r).exists()\n') % (marker, marker)
                elif sid == '0005':
                    text = 'from pathlib import Path; Path(%r).write_text("ready")' % marker
                else:
                    text = 'pass'
                return [sys.executable,'-B','-c',text], None
            def collect(sid, root):
                return dict(sequence_id=sid,complete_source_report_readback=True,synthetic=True)
            output=Path(tmp)/'run'
            got=run_dynamic(['0001','0002','0003','0004','0005'],output,accepted=[],active=[],
                admit_launch=lambda sid,live:dict(sequence_id=sid,synthetic=True),
                command_for=command,collect_and_verify=collect,
                observe=lambda sid,p,root:dict(sequence_id=sid,pid=p.pid),interval=0.05)
            self.assertEqual(len(got),5)
            rows=[json.loads(x) for x in (output/'steps.jsonl').read_text().splitlines()]
            fifth=next(i for i,r in enumerate(rows) if r['phase']=='process_started' and r['sequence_id']=='0005')
            first_exit=next(i for i,r in enumerate(rows) if r['phase']=='process_exited' and r['sequence_id']=='0001')
            self.assertLess(fifth,first_exit)

    def test_rolling_window_original_order(self):
        o, records=owner()
        with pool.OrderedSelection(o,records,{'nested':[]},{}) as selection:
            self.assertEqual(len(o.executor.jobs),4)
            for i,record in enumerate(records):
                self.assertEqual(selection.result(record),dict(value=i))
                self.assertLessEqual(len(selection.jobs),4)
        self.assertEqual(len(o.executor.jobs),11)
        self.assertEqual(o.worker_refs,{'a'*64,'b'*64})

    def test_input_snapshot_not_mutated(self):
        o,records=owner(); context={'nested':[1]}
        with pool.OrderedSelection(o,records,context,{}) as selection:
            context['nested'].append(2)
            self.assertEqual(selection.context,{'nested':[1]})
            for r in records: selection.result(r)

    def test_wrong_candidate_order_reject(self):
        o,records=owner()
        with self.assertRaises(ValueError):
            with pool.OrderedSelection(o,records,{}, {}) as selection: selection.result(records[1])
        self.assertTrue(o.poisoned)

    def test_worker_identity_and_references_reject(self):
        for change in [lambda x:dict(x,index=False),lambda x:dict(x,input_sha256='bad'),
                       lambda x:dict(x,witness_refs=[]),lambda x:dict(x,numeric_source_sha256='bad')]:
            o,records=owner(change)
            with self.assertRaises(ValueError):
                with pool.OrderedSelection(o,records,{}, {}) as selection: selection.result(records[0])
            self.assertTrue(o.poisoned)

    def test_failure_propagates_without_retry(self):
        o,records=owner(lambda x:RuntimeError('synthetic failure'))
        with self.assertRaises(RuntimeError):
            with pool.OrderedSelection(o,records,{}, {}) as selection: selection.result(records[0])
        self.assertEqual(len(o.executor.jobs),4)

    def test_adapter_full_ast_roundtrip(self):
        source='''def verify_database(path, expected_sha256, progress):
    refs=set()
    for record in records:
        result=numeric.verify_candidate(record, context, config, witness)
        assert result
    assert set() == refs, "orphan or unverified witness rows"
    return result
'''
        original=ast.parse(source).body[0]
        changed=adapter.overlay_function(original)
        self.assertEqual(adapter.shape(original),adapter.shape(adapter.restore_function(changed)))
        compile(ast.Module(body=[changed],type_ignores=[]),'synthetic-parent','exec')

    def test_spawn_two_children_no_oracle(self):
        context=multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=2,mp_context=context,initializer=initialize_synthetic,
                                 initargs=(context.Barrier(2),)) as executor:
            futures=[executor.submit(synthetic_child,i) for i in range(8)]
            rows=[f.result() for f in futures]
        self.assertEqual([r[0] for r in rows],list(range(8)))
        self.assertTrue(all(pid != os.getpid() for _,pid in rows))
        self.assertEqual(len({pid for _,pid in rows}),2)


if __name__ == '__main__':
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux synthetic controls only; no Mac computation')
    unittest.main()
