"""Eight first-time local supplements, serial, with no failed-attempt retry.

Schedule by immutable database size only; per-sequence event traversal, numerical
operators, original budgets and tolerances are unchanged. No model or target
oracle is executed. Every successful unit is completely collected before the
next unit starts. Existing archives and all attempted outputs are preserved.
"""
from pathlib import Path
import datetime
import json
import os
import resource
import subprocess
import sys
import time

import run_remaining_five_scope_sequence_once as runner

e = runner.original
HERE = Path(__file__).resolve().parent
RUNNER_SHA = 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26'


def main():
    assert e.ref(runner.__file__)['sha256'] == RUNNER_SHA
    controls = e.read_ref(e.ref(HERE/'remaining-five-scope-entry-controls-20261029.json'))
    assert controls['entry'] == e.ref(runner.__file__)
    assert controls['collector'] == e.ref(HERE/'collect_remaining_five_scope_sequence.py')
    passed = []
    for sequence in ('0087','0078'):
        dispatch = json.loads((HERE/('first'+sequence+'-original-five-scopes-once-dispatch.json')).read_bytes())
        receipt = Path(dispatch['output'])/'complete-five-scope-readback.json'
        r = e.read_ref(e.ref(receipt))
        assert r['sequence_id'] == sequence and r['full46_teacher_admitted'] is False
        assert r.get('five_scopes_completed_in_original_order',r.get('all_five_numeric_checks_completed_and_read_back')) is True
        passed.append(e.ref(receipt))
    context = e.prepare_contract()
    manifest = e.read_ref(context['manifest'])
    rows = [r for r in manifest['rows'] if r['sequence_id'] not in {'0087','0078'}]
    def database_size(row):
        return next(m['bytes'] for m in row['storage']['members'] if m['path'].endswith('.sqlite'))
    rows.sort(key=lambda r:(database_size(r),r['sequence_id']))
    selected = rows[:8]
    assert len(selected) == len({r['sequence_id'] for r in selected}) == 8
    out = HERE/'next-eight-five-scope-first-attempts-20261029'
    assert not out.exists()
    resources = e.resource_admission(out, max(database_size(r) for r in selected))
    assert resources['external_free_bytes'] > sum(database_size(r) for r in selected) + 20*1024**3
    out.mkdir()
    started=e.now()
    plan=dict(started=started,entry=e.ref(__file__),runner=e.ref(runner.__file__),
        collector=e.ref(HERE/'collect_remaining_five_scope_sequence.py'),controls=e.ref(HERE/'remaining-five-scope-entry-controls-20261029.json'),
        manifest=context['manifest'],prior_five_scope_readbacks=passed,
        sequences=[dict(sequence_id=r['sequence_id'],database_bytes=database_size(r),source_task=r['source_task'],
            archive_sha256=r['archive_sha256']) for r in selected],
        stage_order=list(e.ORDER),resource_admission=resources,
        authority='Direct human request to complete A-K: first missing-five executions only; no failed scope is retried.',
        changed_event_order=False,changed_numeric_functions=False,semantic_ATOL_RTOL=[1e-8,1e-8],
        concurrent_numeric_children=1,target_trajectory_rerun=False,network_transfer=False,
        remote_task_mutations=False,automatic_retry=False)
    e.write(out/'plan.json',plan)
    completed=[]
    for row in selected:
        sequence=row['sequence_id'];attempt=out/('sequence'+sequence)
        # A resource hold occurs before this sequence's execution is admitted.
        try:
            fresh=e.resource_admission(attempt,database_size(row))
        except AssertionError as error:
            e.write(out/'resource-hold.json',dict(at=e.now(),sequence_id=sequence,reason=str(error),
                completed=completed,numerical_attempt_started_for_this_sequence=False,automatic_retry=False))
            print(json.dumps(dict(state='resource_hold',sequence_id=sequence,reason=str(error))),flush=True)
            return
        wall=time.monotonic();cpu_before=resource.getrusage(resource.RUSAGE_CHILDREN);attempt_started=e.now()
        log=out/('sequence'+sequence+'.stdout.log')
        with log.open('x') as stream:
            p=subprocess.Popen([sys.executable,'-u',str(HERE/'run_remaining_five_scope_sequence_once.py'),
                '--sequence',sequence,'--output',str(attempt)],stdout=stream,stderr=subprocess.STDOUT)
            dispatch=dict(started=attempt_started,sequence_id=sequence,PID=p.pid,output=str(attempt),
                entry=plan['runner'],resource_admission=fresh,automatic_retry=False)
            e.write(out/('sequence'+sequence+'-dispatch.json'),dispatch)
            print(json.dumps(dict(event='sequence_started',**dispatch)),flush=True)
            rc=p.wait()
        usage=resource.getrusage(resource.RUSAGE_CHILDREN)
        terminal=dict(started=attempt_started,finished=e.now(),exit_code=rc,pid=p.pid,entry=plan['runner'],
            wall_seconds=time.monotonic()-wall,CPU_seconds=usage.ru_utime+usage.ru_stime-cpu_before.ru_utime-cpu_before.ru_stime,
            stdout=e.ref(log),automatic_retry=False)
        e.write(attempt/'process-exit.json' if attempt.exists() else out/('sequence'+sequence+'-admission-exit.json'),terminal)
        if rc:
            e.write(out/'failed-preserved.json',dict(at=e.now(),sequence_id=sequence,terminal=terminal,
                completed=completed,remaining_not_started=[r['sequence_id'] for r in selected if r['sequence_id'] not in {x['sequence_id'] for x in completed} and r['sequence_id']!=sequence],
                automatic_retry=False,original_archives_and_failed_outputs_preserved=True))
            raise SystemExit(rc)
        collection_log=out/('sequence'+sequence+'-collection.stdout.log')
        with collection_log.open('x') as stream:
            result=subprocess.run([sys.executable,str(HERE/'collect_remaining_five_scope_sequence.py'),
                '--output',str(attempt)],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            e.write(out/'collection-failed-preserved.json',dict(at=e.now(),sequence_id=sequence,
                collection_exit_code=result.returncode,collection_log=e.ref(collection_log),completed=completed,
                numerical_execution_exit_code=0,automatic_retry=False))
            raise SystemExit(result.returncode)
        receipt=e.ref(attempt/'complete-five-scope-readback.json')
        admitted=e.read_ref(receipt)
        assert admitted['all_five_numeric_checks_completed_and_read_back'] and not admitted['full46_teacher_admitted']
        item=dict(sequence_id=sequence,receipt=receipt,wall_seconds=admitted['measured']['wall_seconds'],
                  CPU_seconds=admitted['measured']['CPU_seconds'],events=admitted['events'])
        completed.append(item)
        e.write(out/('completed-through-'+sequence+'.json'),dict(at=e.now(),completed=completed,full46_teacher_admitted=False))
        print(json.dumps(dict(event='sequence_collected',**item)),flush=True)
    e.write(out/'batch-completion.json',dict(started=started,finished=e.now(),completed=completed,
        plan=e.ref(out/'plan.json'),first_numerical_attempts=8,complete_five_scope_readbacks=8,
        target_trajectory_factor_joined=False,full46_teacher_admitted=False,priority_training_admitted=False,
        remote_tasks_modified=False,automatic_retry=False))
    print(json.dumps(dict(event='eight_first_attempts_completed',sequences=[x['sequence_id'] for x in completed],
        completion=e.ref(out/'batch-completion.json'),full46_teacher_admitted=False)),flush=True)


if __name__=='__main__':
    main()
