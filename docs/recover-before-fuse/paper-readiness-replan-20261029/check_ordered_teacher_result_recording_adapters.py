"""Synthetic interface controls; no real oracle, database, model or worker."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location(
    'recording_candidate', Path(__file__).with_name('ordered_teacher_result_recording_adapters.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Stream:
    def __init__(self): self.rows = []
    def append(self, *args): self.rows.append(args)


class Selection:
    def __init__(self): self.calls = []; self.exit_args = None
    def __enter__(self): return self
    def result(self, record): self.calls.append(record); return {'value': 3.0}
    def __exit__(self, *args): self.exit_args = args; return False


class Controls(unittest.TestCase):
    def setUp(self):
        self.record = {'probe_witness': {'before_sha256': 'a'*64,
                                         'after_sha256': 'b'*64}}

    def test_original_called_once_and_return_identity_preserved(self):
        calls=[]; result={'vector':[1.0]}; seen=[]
        def original(record, context, config, witness):
            calls.append((record,context,config))
            witness('a'*64);witness('b'*64)
            return result
        numeric=SimpleNamespace(verify_candidate=original); out=Stream()
        with module.record_original_numeric_calls(numeric,out):
            actual=numeric.verify_candidate(self.record,{'event':1},{'budget':256},
                                             lambda key:seen.append(key) or {'key':key})
            self.assertIs(actual,result)
        self.assertIs(numeric.verify_candidate,original)
        self.assertEqual(len(calls),1);self.assertEqual(len(out.rows),1)
        self.assertEqual(out.rows[0][3],set(seen))

    def test_original_failure_propagates_without_success_record(self):
        error=RuntimeError('synthetic failure')
        def original(*args): raise error
        numeric=SimpleNamespace(verify_candidate=original);out=Stream()
        with self.assertRaises(RuntimeError) as raised:
            with module.record_original_numeric_calls(numeric,out):
                numeric.verify_candidate(self.record,{}, {},lambda key:None)
        self.assertIs(raised.exception,error)
        self.assertIs(numeric.verify_candidate,original);self.assertEqual(out.rows,[])

    def test_record_failure_does_not_return_numerical_success(self):
        def original(*args): return {'value':3.0}
        class Broken:
            def append(self,*args):raise OSError('synthetic output failure')
        numeric=SimpleNamespace(verify_candidate=original)
        with self.assertRaises(OSError):
            with module.record_original_numeric_calls(numeric,Broken()):
                numeric.verify_candidate(self.record,{}, {},lambda key:None)
        self.assertIs(numeric.verify_candidate,original)

    def test_candidate_delegates_and_records_original_inputs(self):
        selection=Selection();out=Stream();ctx={'event':1};cfg={'budget':256}
        wrapper=module.RecordingSelection(selection,[self.record],ctx,cfg,out)
        ctx['event']=2;cfg['budget']=1
        with wrapper:
            self.assertEqual(wrapper.result(self.record),{'value':3.0})
        self.assertEqual(selection.calls,[self.record])
        self.assertEqual(out.rows[0][1],{'event':1})
        self.assertEqual(out.rows[0][2],{'budget':256})
        self.assertEqual(out.rows[0][3],{'a'*64,'b'*64})
        self.assertEqual(selection.exit_args,(None,None,None))

    def test_candidate_exception_reaches_original_selection_exit(self):
        selection=Selection();out=Stream();error=RuntimeError('parent assertion')
        with self.assertRaises(RuntimeError):
            with module.RecordingSelection(selection,[self.record],{}, {},out):
                raise error
        self.assertIs(selection.exit_args[1],error)
        self.assertEqual(out.rows,[])

    def test_parent_reference_gate_is_delegated_unchanged(self):
        calls=[];refs={'a'*64}
        pool=SimpleNamespace(assert_complete_parent_refs=lambda value:calls.append(value))
        module.RecordingPool(pool,Stream()).assert_complete_parent_refs(refs)
        self.assertEqual(calls,[refs]);self.assertIs(calls[0],refs)

    def test_changed_numeric_binding_is_rejected_not_overwritten(self):
        original=lambda *args:None;other=lambda *args:None
        numeric=SimpleNamespace(verify_candidate=original)
        with self.assertRaises(RuntimeError):
            with module.record_original_numeric_calls(numeric,Stream()):
                numeric.verify_candidate=other
        self.assertIs(numeric.verify_candidate,other)


if __name__ == '__main__': unittest.main()
