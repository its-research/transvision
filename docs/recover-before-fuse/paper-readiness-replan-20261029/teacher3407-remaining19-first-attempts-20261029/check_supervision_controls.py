"""Synthetic /tmp-only supervision controls. Never load an experiment oracle."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ENTRY = Path(__file__).resolve().with_name('supervise_first19_once.py')


def load():
    spec = importlib.util.spec_from_file_location('supervision_control_subject', ENTRY)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def rejects(call, exceptions=(AssertionError, FileExistsError, FileNotFoundError)):
    try:call()
    except exceptions:return
    raise AssertionError('expected rejection')


def main(output):
    checks=[]
    def passed(name):checks.append(dict(name=name,passed=True))
    with tempfile.TemporaryDirectory(prefix='rbf-first19-supervision-controls-',dir='/tmp') as directory:
        root=Path(directory); m=load()
        claim=root/'claim.json';m.write(claim,{'synthetic':True})
        rejects(lambda:m.write(claim,{'synthetic':False}));passed('exclusive_claim_rejects_duplicate')
        lineage=root/'lineage';lineage.mkdir()
        attempt=lineage/'attempt';attempt.mkdir()
        m.write(attempt/'attempt-start.json',{'sequence_id':'0049','synthetic':True})
        assert m.prior_activity('0049',[lineage]);passed('global_existing_attempt_rejected')
        assert not m.prior_activity('0025',[lineage]);passed('different_sequence_not_rejected')
        m.write(lineage/'sequence0025-dispatch.json',{'sequence_id':'0025','synthetic':True})
        assert m.prior_activity('0025',[lineage]);passed('global_existing_dispatch_rejected')
        m.write(lineage/'sequence0070-claim.json',{'sequence_id':'0070','synthetic':True})
        assert m.prior_activity('0070',[lineage]);passed('global_existing_claim_rejected')
        (lineage/'sequence0001').mkdir()
        assert m.prior_activity('0001',[lineage]);passed('existing_output_directory_rejected')
        bad=lineage/'bad';bad.mkdir();(bad/'attempt-start.json').write_text('{')
        rejects(lambda:m.prior_activity('0008',[lineage]));passed('malformed_attempt_record_fails_closed')
        script=root/'success.py';script.write_text('import os; print(os.getsid(0)==os.getpid())\n')
        result=m.wait_child([sys.executable,'-B',str(script)],root/'success.log',m.ref(script))
        assert result['exit_code']==0 and result['signal'] is None
        assert result['CPU_seconds']>=0 and result['wall_seconds']>=0
        assert (root/'success.log').read_text().strip()=='True'
        passed('wait4_success_CPU_and_separate_session')
        script=root/'failure.py';script.write_text('raise SystemExit(7)\n')
        result=m.wait_child([sys.executable,'-B',str(script)],root/'failure.log',m.ref(script))
        assert result['exit_code']==7 and result['signal'] is None
        passed('wait4_nonzero_exit_preserved')
        script=root/'synthetic_termination.py';script.write_text('import os,signal;os.kill(os.getpid(),signal.SIGTERM)\n')
        result=m.wait_child([sys.executable,'-B',str(script)],root/'signal.log',m.ref(script))
        assert result['exit_code']==-15 and result['signal']==15
        passed('wait4_signal_preserved')
        for state in ('numeric_or_admission_failed_preserved','collection_failed_preserved'):
            calls=[]
            def execute(row):
                calls.append(row['sequence_id']);return dict(sequence_id=row['sequence_id'],state=state)
            complete,failed=m.run_serial([{'sequence_id':'0049'},{'sequence_id':'0025'}],execute)
            assert calls==['0049'] and not complete and failed['state']==state
            passed(state+'_stops_before_next_sequence')
        calls=[]
        def collect_success(row):
            calls.append(row['sequence_id']);return dict(sequence_id=row['sequence_id'],state='collected_original_five_scopes')
        complete,failed=m.run_serial([{'sequence_id':'0049'},{'sequence_id':'0025'}],collect_success)
        assert calls==['0049','0025'] and len(complete)==2 and failed is None
        passed('serial_success_advances_once')
        launch=load();launch.BATCH_CLAIM=claim
        launch.load_plan=lambda sha:({'sha256':sha},{'sequences':[]})
        rejects(lambda:launch.launch('synthetic'))
        passed('actual_launch_function_rejects_consumed_batch_claim')
        direct=load();direct.HERE=root/'direct';direct.HERE.mkdir();direct.BATCH_CLAIM=direct.HERE/'absent.json'
        direct.load_plan=lambda sha:({'sha256':sha},{})
        rejects(lambda:direct.supervise('synthetic'))
        passed('direct_supervise_without_launch_claim_rejected')
        # Actual execute_unit orchestration with no experiment imports: temporary
        # stdlib-only runner and failing collector, both visibly synthetic.
        unit=load();unit.HERE=root/'synthetic-unit';unit.HERE.mkdir()
        unit.T=root/'unused-lineage';unit.P=root/'unused-project';unit.PYTHON=Path(sys.executable)
        unit.RUNNER=unit.HERE/'synthetic_runner.py';unit.COLLECTOR=unit.HERE/'synthetic_collector.py'
        unit.ORIGINAL_IO=unit.HERE/'synthetic_original_IO.py';unit.ORIGINAL_IO.write_text('# synthetic IO only\n')
        unit.RUNNER.write_text("import argparse,pathlib\np=argparse.ArgumentParser();p.add_argument('--sequence');p.add_argument('--output');a=p.parse_args();pathlib.Path(a.output).mkdir()\n")
        unit.COLLECTOR.write_text("raise SystemExit(9)\n")
        fake_runner=types.SimpleNamespace(original=types.SimpleNamespace(resource_admission=lambda *args:{'limits_applied':False}))
        row=dict(sequence_id='0049',database_bytes=1,source_task='synthetic',archive_sha256='a'*64)
        plan=dict(runner=unit.ref(unit.RUNNER),collector=unit.ref(unit.COLLECTOR),original_IO_entry=unit.ref(unit.ORIGINAL_IO))
        result=unit.execute_unit(row,{'synthetic':True},plan,fake_runner)
        assert result['state']=='collection_failed_preserved'
        terminal=json.loads((unit.HERE/'sequence0049/process-exit.json').read_text())
        dispatch=json.loads((unit.HERE/'sequence0049-dispatch.json').read_text())
        assert terminal['entry']==plan['runner'] and terminal['pid']==dispatch['PID']
        assert terminal['exit_code']==0 and terminal['stdout']==unit.ref(unit.HERE/'sequence0049.stdout.log')
        assert json.loads((unit.HERE/'sequence0049-collection-exit.json').read_text())['exit_code']==9
        collector_dispatch=json.loads((unit.HERE/'sequence0049-collection-dispatch.json').read_text())
        collector_terminal=json.loads((unit.HERE/'sequence0049-collection-exit.json').read_text())
        assert collector_dispatch['PID']==collector_terminal['pid'] and collector_dispatch['entry']==plan['collector']
        assert collector_dispatch['command']==collector_terminal['child_command']
        passed('actual_unit_numeric_schema_and_collector_failure_preserved')
        passed('actual_collector_dispatch_PID_command_and_entry_preserved')
        rejects(lambda:unit.execute_unit(row,{'synthetic':True},plan,fake_runner))
        passed('actual_unit_second_execution_rejected')
        unit.verify_frozen_entries(plan)
        for name in ('RUNNER','COLLECTOR','ORIGINAL_IO'):
            path=getattr(unit,name);original=path.read_bytes();path.write_bytes(original+b'# synthetic drift\n')
            rejects(lambda:unit.verify_frozen_entries(plan))
            path.write_bytes(original);passed(name.lower()+'_byte_drift_rejected')
        out=unit.HERE/'sequence0049'
        completion=unit.write(out/'completion.json',{'synthetic_control_only':True})
        terminal_ref=unit.ref(out/'process-exit.json')
        receipt=dict(sequence_id='0049',all_five_numeric_checks_completed_and_read_back=True,
            original_semantic_ATOL_RTOL=[1e-8,1e-8],original_source_task='synthetic',
            original_archive={'sha256':'a'*64},entry=plan['runner'],original_IO_entry=plan['original_IO_entry'],
            collector=plan['collector'],completion=completion,process_exit=terminal_ref,
            full46_teacher_admitted=False,priority_training_admitted=False)
        unit.validate_collected_receipt(receipt,row,plan,out,terminal_ref)
        passed('synthetic_collected_receipt_exact_current_sources_and_paths')
        for field in ('entry','original_IO_entry','collector','completion','process_exit'):
            bad=copy.deepcopy(receipt);bad[field]=dict(bad[field],path=str(root/'wrong-attempt.json'))
            rejects(lambda:unit.validate_collected_receipt(bad,row,plan,out,terminal_ref))
            passed('receipt_'+field+'_wrong_binding_rejected')
        # Integration: mutation by a synthetic numeric child is detected before
        # the collector can start, not just by a helper tested in isolation.
        drift=load();drift.HERE=root/'synthetic-drift-unit';drift.HERE.mkdir()
        drift.T=root/'unused-drift-lineage';drift.P=root/'unused-drift-project';drift.PYTHON=Path(sys.executable)
        drift.RUNNER=drift.HERE/'synthetic_runner.py';drift.COLLECTOR=drift.HERE/'synthetic_collector.py'
        drift.ORIGINAL_IO=drift.HERE/'synthetic_original_IO.py';drift.ORIGINAL_IO.write_text('# synthetic\n')
        drift.COLLECTOR.write_text('raise SystemExit(9)\n')
        drift.RUNNER.write_text("import argparse,pathlib\np=argparse.ArgumentParser();p.add_argument('--sequence');p.add_argument('--output');a=p.parse_args();pathlib.Path(a.output).mkdir();pathlib.Path("+repr(str(drift.COLLECTOR))+").write_text('raise SystemExit(42)\\n')\n")
        drift_plan=dict(runner=drift.ref(drift.RUNNER),collector=drift.ref(drift.COLLECTOR),original_IO_entry=drift.ref(drift.ORIGINAL_IO))
        rejects(lambda:drift.execute_unit(row,{'synthetic':True},drift_plan,fake_runner))
        assert (drift.HERE/'sequence0049/process-exit.json').exists()
        assert not (drift.HERE/'sequence0049-collection-dispatch.json').exists()
        passed('post_numeric_source_drift_blocks_collector_launch')
    record=dict(kind='teacher3407_remaining19_supervision_synthetic_controls_v1',
        at=m.now(),entry=m.ref(ENTRY),control_source=m.ref(__file__),checks=checks,
        passed=len(checks),synthetic_temp_children_only=True,model_or_oracle_loaded=False,
        real_sequence_execution=False,numerical_acceptance=False,temporary_children_reaped=True)
    m.write(output,record)
    print(json.dumps(dict(controls=m.ref(output),passed=len(checks),numerical_execution=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path)
    main(parser.parse_args().output.absolute())
