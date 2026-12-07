"""Finish the other 36 first-time missing-five checks after the first ten.

One local child at a time, exact source-bound original numerical functions.
No retries or continuation after a failed unit; no target/trajectory execution.
"""
from pathlib import Path
import json
import resource
import subprocess
import sys
import time

import run_remaining_five_scope_sequence_once as runner

e=runner.original
HERE=Path(__file__).resolve().parent
RUNNER_SHA='e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26'


def prior_ten():
    """Only fully collected matching inputs are excluded from first execution."""
    assert e.ref(runner.__file__)['sha256']==RUNNER_SHA
    controls=e.read_ref(e.ref(HERE/'remaining-five-scope-entry-controls-20261029.json'))
    assert controls['entry']==e.ref(runner.__file__)
    assert controls['collector']==e.ref(HERE/'collect_remaining_five_scope_sequence.py')
    context=e.prepare_contract();manifest=e.read_ref(context['manifest'])
    by_id={r['sequence_id']:r for r in manifest['rows']}
    first=HERE/'next-eight-five-scope-first-attempts-20261029'
    assert not any((first/n).exists() for n in ('failed-preserved.json','collection-failed-preserved.json','resource-hold.json'))
    batch_ref=e.ref(first/'batch-completion.json');batch=e.read_ref(batch_ref)
    assert batch['complete_five_scope_readbacks']==batch['first_numerical_attempts']==8
    assert batch['full46_teacher_admitted'] is batch['priority_training_admitted'] is False
    receipts=[r['receipt'] for r in batch['completed']]
    for seq in ('0087','0078'):
        d=json.loads((HERE/('first'+seq+'-original-five-scopes-once-dispatch.json')).read_bytes())
        receipts.append(e.ref(Path(d['output'])/'complete-five-scope-readback.json'))
    done=[]
    for identity in receipts:
        result=e.read_ref(identity);sequence=result['sequence_id'];row=by_id[sequence]
        db=next(x for x in row['storage']['members'] if x['path'].endswith('.sqlite'))
        assert result['original_source_task']==row['source_task']
        assert result['original_archive']['sha256']==row['archive_sha256']
        assert result['original_database']['sha256']==db['sha256'] and result['original_database']['bytes']==db['bytes']
        assert result['original_semantic_ATOL_RTOL']==[1e-8,1e-8]
        assert result['original_report_headers_unchanged'] and not result['full46_teacher_admitted']
        assert result.get('five_scopes_completed_in_original_order',result.get('all_five_numeric_checks_completed_and_read_back')) is True
        complete=e.read_ref(result['completion']);exit_record=e.read_ref(result['process_exit'])
        assert exit_record['exit_code']==0 and complete['all_five_numeric_checks_passed']
        assert complete['scope_order']==list(e.ORDER)
        for stage in complete['stages'].values():e.read_ref(stage['report'])
        done.append(dict(sequence_id=sequence,receipt=identity))
    assert len(done)==len({r['sequence_id'] for r in done})==10
    return context,manifest,done,batch_ref,controls


def main():
    context,manifest,done,batch_ref,controls=prior_ten()
    completed_ids={r['sequence_id'] for r in done}
    def size(row):return next(x['bytes'] for x in row['storage']['members'] if x['path'].endswith('.sqlite'))
    selected=sorted([r for r in manifest['rows'] if r['sequence_id'] not in completed_ids],key=lambda r:(size(r),r['sequence_id']))
    assert len(selected)==36 and len(selected)+len(done)==46
    out=HERE/'remaining36-five-scope-first-attempts-20261029'
    assert not out.exists()
    admission=e.resource_admission(out,max(size(r) for r in selected))
    assert admission['external_free_bytes']>sum(size(r) for r in selected)+20*1024**3
    out.mkdir();started=e.now()
    plan=dict(started=started,entry=e.ref(__file__),runner=e.ref(runner.__file__),
        collector=controls['collector'],manifest=context['manifest'],prior_ten=done,prior_eight_batch=batch_ref,
        source_scope=context['proofs']['scope'],sequences=[dict(sequence_id=r['sequence_id'],database_bytes=size(r),
            source_task=r['source_task'],archive_sha256=r['archive_sha256']) for r in selected],
        resource_admission=admission,stage_order=list(e.ORDER),original_semantic_ATOL_RTOL=[1e-8,1e-8],
        authority='Direct human complete-A-K goal, first missing-five numerical checks only. No retry of a failed scope or publication/transfer.',
        changed_event_order=False,changed_numerical_functions=False,changed_input_model_or_budgets=False,
        concurrent_children=1,network_transfer=False,remote_task_mutations=False,target_trajectory_rerun=False,
        automatic_retry=False,source_or_failed_output_deletion=False,full46_teacher_admitted=False)
    e.write(out/'plan.json',plan);collected=[]
    for row in selected:
        seq=row['sequence_id'];attempt=out/('sequence'+seq)
        # A rejected admission is recorded as a hold before numerical execution.
        try:fresh=e.resource_admission(attempt,size(row))
        except AssertionError as error:
            e.write(out/'resource-hold.json',dict(at=e.now(),sequence_id=seq,reason=str(error),
                completed=collected,numerical_attempt_started_for_this_sequence=False,automatic_retry=False))
            print(json.dumps(dict(state='resource_hold',sequence_id=seq,reason=str(error))),flush=True)
            return
        wall=time.monotonic();before=resource.getrusage(resource.RUSAGE_CHILDREN);actual_start=e.now()
        log=out/('sequence'+seq+'.stdout.log')
        with log.open('x') as stream:
            p=subprocess.Popen([sys.executable,'-u',str(HERE/'run_remaining_five_scope_sequence_once.py'),
                '--sequence',seq,'--output',str(attempt)],stdout=stream,stderr=subprocess.STDOUT)
            dispatch=dict(started=actual_start,seed=3407,sequence_id=seq,PID=p.pid,output=str(attempt),
                entry=plan['runner'],resource_admission=fresh,automatic_retry=False)
            e.write(out/('sequence'+seq+'-dispatch.json'),dispatch)
            print(json.dumps(dict(event='sequence_started',**dispatch)),flush=True);rc=p.wait()
        usage=resource.getrusage(resource.RUSAGE_CHILDREN)
        terminal=dict(started=actual_start,finished=e.now(),exit_code=rc,pid=p.pid,entry=plan['runner'],
            wall_seconds=time.monotonic()-wall,CPU_seconds=usage.ru_utime+usage.ru_stime-before.ru_utime-before.ru_stime,
            stdout=e.ref(log),automatic_retry=False)
        e.write(attempt/'process-exit.json' if attempt.exists() else out/('sequence'+seq+'-admission-exit.json'),terminal)
        if rc:
            e.write(out/'failed-preserved.json',dict(at=e.now(),sequence_id=seq,terminal=terminal,completed=collected,
                remaining_not_started=[r['sequence_id'] for r in selected if r['sequence_id'] not in {x['sequence_id'] for x in collected} and r['sequence_id']!=seq],
                automatic_retry=False,original_archives_and_failed_outputs_preserved=True))
            raise SystemExit(rc)
        log=out/('sequence'+seq+'-collection.stdout.log')
        with log.open('x') as stream:
            result=subprocess.run([sys.executable,str(HERE/'collect_remaining_five_scope_sequence.py'),
                '--output',str(attempt)],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            e.write(out/'collection-failed-preserved.json',dict(at=e.now(),sequence_id=seq,
                collection_exit_code=result.returncode,collection_log=e.ref(log),completed=collected,
                numerical_execution_exit_code=0,automatic_retry=False))
            raise SystemExit(result.returncode)
        receipt=e.ref(attempt/'complete-five-scope-readback.json');verified=e.read_ref(receipt)
        assert verified['all_five_numeric_checks_completed_and_read_back'] and not verified['full46_teacher_admitted']
        item=dict(sequence_id=seq,receipt=receipt,wall_seconds=verified['measured']['wall_seconds'],
            CPU_seconds=verified['measured']['CPU_seconds'],events=verified['events'])
        collected.append(item);e.write(out/('completed-through-'+seq+'.json'),dict(at=e.now(),completed=collected,full46_teacher_admitted=False))
        print(json.dumps(dict(event='sequence_collected',**item)),flush=True)
    e.write(out/'batch-completion.json',dict(started=started,finished=e.now(),completed=collected,plan=e.ref(out/'plan.json'),
        first_numerical_attempts=36,complete_five_scope_readbacks=36,original_five_scope_coverage_with_prior=46,
        target_trajectory_factor_joined=False,full46_teacher_admitted=False,priority_training_admitted=False,
        remote_tasks_modified=False,automatic_retry=False))
    print(json.dumps(dict(event='remaining36_first_attempts_completed',completion=e.ref(out/'batch-completion.json'),
        full46_teacher_admitted=False)),flush=True)


if __name__=='__main__':main()
