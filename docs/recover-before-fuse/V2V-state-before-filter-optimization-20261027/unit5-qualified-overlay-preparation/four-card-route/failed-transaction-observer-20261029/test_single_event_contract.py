"""Software invariants only: never imports the production runtime or calls a model."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import datetime
from single_event_common import (canonical, record, relative_file, selected_event,
                                 verify, verify_authorization, verify_trace)
from collect_single_event import inspect
from release_single_event_once import worker_gate, EXPECTED, HALVES, Q4

HERE=Path(__file__).resolve().parent
CONTRACT=json.loads((HERE/'single-event-contract.json').read_bytes())
CONTRACT_SHA=record(HERE/'single-event-contract.json')['sha256']


def fixture_trace():
    snapshot=dict(in_transaction=True,prefix_over_limit=True,frontier_over_limit=False,
                  total_prefix_rows=1000001,prefix_limit=1000000)
    event=CONTRACT['event']['event_id']
    return [dict(ordinal=0,phase='observer:installed',event_id=None,extra={}),
            dict(ordinal=1,phase='step:before',event_id=event,extra=None),
            dict(ordinal=2,phase='_storage_counts:exception',event_id=event,snapshot=snapshot,
                 extra={'type':'ValueError','message':'test storage exception'}),
            dict(ordinal=3,phase='observer:exit',event_id=None,extra={'observation_errors':[]})]


class ContractTests(unittest.TestCase):
    def test_actual_original_event_and_full_partition(self):
        receipt=json.loads((HERE/'single-event-input-readback.json').read_bytes())
        lines=(Path(receipt['local_paths']['inputs'])/CONTRACT['original_case']['schedule']).read_bytes().splitlines(keepends=True)
        events,event=selected_event(lines,CONTRACT['unit'],272)
        self.assertEqual(event,CONTRACT['event']);self.assertEqual(events[1054],CONTRACT['previous_event'])
        self.assertEqual(hashlib.sha256(lines[1055]).hexdigest(),CONTRACT['event_original_line_sha256'])

    def test_changed_full_schedule_rejected(self):
        with self.assertRaisesRegex(ValueError,'full schedule'):
            selected_event([b'{}\n'],CONTRACT['unit'],272)

    def test_event_ordinal_outside_scope_rejected(self):
        for ordinal in (-1,310,True):
            with self.assertRaisesRegex(ValueError,'ordinal'):
                selected_event([],CONTRACT['unit'],ordinal)

    def grant(self):
        return dict(human_approved=True,contract_sha256=CONTRACT_SHA,unit_index=5,event_ordinal=272,
                    maximum_event_calls=1,automatic_retry=False,human_response='synthetic authorization control only')

    def test_grant_scope_positive_synthetic(self):
        verify_authorization(self.grant(),CONTRACT_SHA)

    def test_changed_grant_scope_rejected(self):
        for key,value in [('unit_index',4),('event_ordinal',271),('maximum_event_calls',2),
                          ('automatic_retry',True),('contract_sha256','0'*64),('human_approved',False),('human_response','')]:
            grant=self.grant();grant[key]=value
            with self.assertRaises(ValueError,msg=key):verify_authorization(grant,CONTRACT_SHA)

    def test_missing_grant_rejected(self):
        with self.assertRaises(ValueError):verify_authorization({},CONTRACT_SHA)

    def test_source_bytes_tamper_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            path=Path(directory)/'source';path.write_bytes(b'abc');pin=record(path);path.write_bytes(b'abd')
            with self.assertRaisesRegex(ValueError,'identity'):verify(path,pin)

    def test_source_size_tamper_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            path=Path(directory)/'source';path.write_bytes(b'abc');pin=record(path);pin['bytes']=4
            with self.assertRaisesRegex(ValueError,'identity'):verify(path,pin)

    def test_path_escape_rejected(self):
        for name in ('../other','/etc/passwd','a/../../other'):
            with self.assertRaises(ValueError):relative_file(HERE,name)

    def test_pre_rollback_overflow_observed(self):
        result=verify_trace(fixture_trace(),CONTRACT['event']['event_id'])
        self.assertTrue(result['measured_prefix_overflow']);self.assertFalse(result['measured_frontier_overflow'])

    def test_post_rollback_not_valid_capacity_evidence(self):
        trace=fixture_trace();trace[2]['snapshot']['in_transaction']=False
        with self.assertRaisesRegex(ValueError,'rollback'):verify_trace(trace,CONTRACT['event']['event_id'])

    def test_trace_wrong_event_rejected(self):
        trace=fixture_trace();trace[2]['event_id']='other'
        with self.assertRaisesRegex(ValueError,'event'):verify_trace(trace,CONTRACT['event']['event_id'])

    def test_trace_incomplete_rejected(self):
        with self.assertRaisesRegex(ValueError,'lifecycle'):verify_trace(fixture_trace()[:-1],CONTRACT['event']['event_id'])

    def test_observer_error_rejected(self):
        trace=fixture_trace();trace[-1]['extra']['observation_errors']=[{'phase':'sink'}]
        with self.assertRaisesRegex(ValueError,'errors'):verify_trace(trace,CONTRACT['event']['event_id'])

    def test_multiple_transactions_rejected(self):
        trace=fixture_trace();trace.insert(2,copy.deepcopy(trace[1]))
        for index,row in enumerate(trace):row['ordinal']=index
        with self.assertRaisesRegex(ValueError,'exactly one'):verify_trace(trace,CONTRACT['event']['event_id'])

    def test_frozen_budget_and_method_pins(self):
        limits=CONTRACT['original_database_head']['meta']['config']
        self.assertEqual((limits['max_total_prefix_nodes'],limits['max_total_frontier']),(1000000,65536))
        self.assertEqual(len(CONTRACT['runtime_sources']),151)
        self.assertEqual(CONTRACT['semantic_atol'],1e-8);self.assertEqual(CONTRACT['factor_tolerance'],1e-4)
        self.assertFalse(CONTRACT['full_sequence_retry']);self.assertFalse(CONTRACT['numerical_acceptance'])

    def test_entry_only_one_stream_call_no_replay(self):
        tree=ast.parse((HERE/'run_single_event.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        streamcalls=[n for n in calls if isinstance(n.func.value,ast.Name) and n.func.value.id=='stream' and n.func.attr=='step']
        self.assertEqual(len(streamcalls),1)
        self.assertFalse(any(n.func.attr in ('replay','execute_remotely','enqueue') for n in calls))
        opens=[n for n in calls if n.func.attr=='open' and isinstance(n.func.value,ast.Name) and n.func.value.id=='ExclusiveCompletionTracker']
        self.assertEqual(len(opens),1);self.assertEqual(ast.unparse(opens[0].args[0]),'copy')

    def test_original_admission_ast_preserved(self):
        original=ast.parse((HERE.parent/'unit5-qualified-output-prefilter-bootstrap.py').read_text())
        main=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        body=next(n for n in main.body if isinstance(n,ast.Try)).body
        cut=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='out' for x in n.targets))
        generated=ast.parse((HERE/'diagnostic_clearml_entry.py').read_text())
        actual=next(n for n in generated.body if isinstance(n,ast.FunctionDef) and n.name=='admit_original_environment')
        self.assertEqual(ast.dump(ast.Module(body=body[:cut],type_ignores=[]),include_attributes=False),
                         ast.dump(ast.Module(body=actual.body[:-1],type_ignores=[]),include_attributes=False))

    def test_collector_keeps_pre_runner_failure_unqualified(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root=Path(directory);f=root/'diagnostic-entry-terminal.json';f.write_bytes(canonical({'status':'entry_failed'}))
            (root/'artifact-layout.json').write_bytes(canonical(dict(archived={f.name:record(f)},identical_original_references={})))
            result=inspect(root,CONTRACT,root/'not-used')
            self.assertFalse(result['complete_diagnostic']);self.assertFalse(result['independent_numeric_accepted'])

    def test_collector_extra_member_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root=Path(directory);(root/'artifact-layout.json').write_bytes(canonical(dict(archived={},identical_original_references={})))
            (root/'unexpected').write_bytes(b'abc')
            with self.assertRaisesRegex(ValueError,'inventory'):inspect(root,CONTRACT,root/'not-used')

    def test_collector_rejects_relabelled_excluded_db(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root=Path(directory);(root/'artifact-layout.json').write_bytes(canonical(dict(archived={},
                identical_original_references={'diagnostic-copy.sqlite':dict(bytes=0,sha256='0'*64,source_task=CONTRACT['source_task'],source_artifact='failed-partial-unit',source_member=CONTRACT['failed_archive']['member'])})))
            with self.assertRaisesRegex(ValueError,'reference'):inspect(root,CONTRACT,root/'not-used')

    def completed_fixture(self, root):
        original=root/'original-input';original.write_bytes(b'unchanged synthetic database bytes')
        out=root/'collected';out.mkdir();output=out/'output';output.mkdir()
        contract=copy.deepcopy(CONTRACT);contract['_verified_contract_sha256']=CONTRACT_SHA
        contract['original_database']=record(original)
        trace=fixture_trace()
        terminal=dict(status='expected_capacity_exception_observed', contract_sha256=CONTRACT_SHA,
            original_source_and_database_unchanged=True,event_calls=1,event_ordinal=272,
            post_transaction_head=contract['original_database_head'],original_budget_unchanged=True,
            independent_numeric_accepted=False,observed_capacity=verify_trace(trace,contract['event']['event_id']))
        (output/'terminal.json').write_bytes(canonical(terminal))
        (output/'capacity-trace.jsonl').write_bytes(b''.join(canonical(x)+b'\n' for x in trace))
        files={p.name:record(p) for p in output.iterdir()}
        files['diagnostic-copy.sqlite']=contract['original_database']
        (output/'files.json').write_bytes(canonical(files))
        layout=dict(archived={'output/'+p.name:record(p) for p in output.iterdir()},
            identical_original_references={'diagnostic-copy.sqlite':dict(contract['original_database'],
                source_task=contract['source_task'],source_artifact=contract['failed_archive']['artifact'],
                source_member=contract['failed_archive']['member'])})
        (out/'artifact-layout.json').write_bytes(canonical(layout))
        return out,contract,original

    def test_collector_complete_diagnostic_still_not_acceptance(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            out,contract,original=self.completed_fixture(Path(directory))
            result=inspect(out,contract,original)
            self.assertTrue(result['complete_diagnostic']);self.assertFalse(result['independent_numeric_accepted'])
            self.assertFalse(result['full81_accepted'])

    def test_collector_excluded_original_bytes_tamper_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            out,contract,original=self.completed_fixture(Path(directory));original.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError,'identity'):inspect(out,contract,original)

    def test_collector_terminal_bytes_tamper_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            out,contract,original=self.completed_fixture(Path(directory))
            (out/'output/terminal.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'identity'):inspect(out,contract,original)

    def workers(self):
        now=datetime.datetime.now(datetime.timezone.utc)
        return now,[dict(id=name,task=None,last_activity_time=now.isoformat(),queues=[{'id':Q4}] if name in HALVES else []) for name in EXPECTED]

    def test_idle_whole_host_gate(self):
        now,workers=self.workers();worker_gate(workers,now)

    def test_overlapping_whole_host_busy_rejected(self):
        now,workers=self.workers()
        for w in workers:
            if w['id'] not in HALVES:w['task']={'id':'preserve-other-job'}
        with self.assertRaisesRegex(ValueError,'preserve'):worker_gate(workers,now)

    def test_missing_physical_worker_rejected(self):
        now,workers=self.workers()
        with self.assertRaisesRegex(ValueError,'view'):worker_gate(workers[:-1],now)

    def test_stale_physical_evidence_rejected(self):
        now,workers=self.workers();workers[0]['last_activity_time']=(now-datetime.timedelta(seconds=181)).isoformat()
        with self.assertRaisesRegex(ValueError,'stale'):worker_gate(workers,now)

    def test_unintended_queue_consumer_rejected(self):
        now,workers=self.workers();workers.append(dict(id='different-host',queues=[{'id':Q4}]))
        with self.assertRaisesRegex(ValueError,'consumers'):worker_gate(workers,now)


if __name__=='__main__':
    unittest.main(verbosity=2)
