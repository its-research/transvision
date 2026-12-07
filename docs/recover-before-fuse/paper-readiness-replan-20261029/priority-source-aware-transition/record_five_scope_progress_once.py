"""Bounded progress snapshot; never starts, resumes, retries or stops work."""
from pathlib import Path
import datetime
import json
import subprocess

import run_original_five_scopes_once as e


def main():
    here=Path(__file__).resolve().parent
    observed=datetime.datetime.now().astimezone()
    attempts={}
    for sequence in ('0087','0078'):
        p=here/('first'+sequence+'-original-five-scopes-once-dispatch.json')
        dispatch=json.loads(p.read_bytes())
        attempts[sequence]=dict(dispatch=dispatch,dispatch_ref=e.ref(p),output=Path(dispatch['output']))
    batch=here/'next-eight-five-scope-first-attempts-20261029'
    batch_plan=json.loads((batch/'plan.json').read_bytes())
    for p in sorted(batch.glob('sequence*-dispatch.json')):
        d=json.loads(p.read_bytes());s=d['sequence_id'];assert s not in attempts
        attempts[s]=dict(dispatch=d,dispatch_ref=e.ref(p),output=Path(d['output']))
    batches=[batch]
    remaining=here/'remaining36-five-scope-first-attempts-20261029'
    if (remaining/'plan.json').exists():
        batches.append(remaining)
        for p in sorted(remaining.glob('sequence*-dispatch.json')):
            d=json.loads(p.read_bytes());s=d['sequence_id'];assert s not in attempts
            attempts[s]=dict(dispatch=d,dispatch_ref=e.ref(p),output=Path(d['output']))
    completed,active,failed=[],[],[]
    for sequence,attempt in attempts.items():
        out=attempt['output'];receipt=out/'complete-five-scope-readback.json'
        started=datetime.datetime.fromisoformat(attempt['dispatch']['started'])
        base=dict(sequence_id=sequence,started=started.isoformat(),dispatch=attempt['dispatch_ref'])
        if receipt.exists():
            identity=e.ref(receipt);r=e.read_ref(identity)
            assert r['sequence_id']==sequence and r['full46_teacher_admitted'] is False
            assert r.get('five_scopes_completed_in_original_order',r.get('all_five_numeric_checks_completed_and_read_back')) is True
            completion=e.read_ref(r['completion'])
            for stage in completion['stages'].values():e.read_ref(stage['report'])
            terminal=e.read_ref(r['process_exit']);assert terminal['exit_code']==0
            completed.append(dict(base,receipt=identity,events=r.get('events',r.get('counts',{}).get('events')),
                observed_qualified_five_scopes=True,six_scope_numeric_coverage=bool(r.get('six_scope_numeric_coverage_for_this_sequence')),
                measured=r['measured'],source_readback_previously_completed=True,
                another_large_input_byte_scan_this_snapshot=False))
            continue
        failure=out/'failure.json'
        if failure.exists():
            f=json.loads(failure.read_bytes());failed.append(dict(base,failure=e.ref(failure),stage=f['stage'],
                error=f['error'],message=f['message'],wall_seconds=f['wall_seconds'],CPU_seconds=f['CPU_seconds']))
            continue
        p=out/'progress.jsonl';progress=[]
        if p.exists():
            for line in p.read_text().splitlines():
                try:progress.append(json.loads(line))
                except json.JSONDecodeError:pass
        first=next((r for r in progress if r['progress'].get('event')=='scope_begin'),None)
        latest=progress[-1] if progress else None
        finished_scopes=[r['stage'] for r in progress if r['progress'].get('event')=='scope_end']
        pid=attempt['dispatch'].get('PID')
        if not pid and (out/'attempt-start.json').exists():pid=json.loads((out/'attempt-start.json').read_bytes())['pid']
        process=None
        if pid:
            result=subprocess.run(['ps','-p',str(pid),'-o','pid=,etime=,time=,rss=,state='],capture_output=True,text=True)
            process=dict(pid=pid,returncode=result.returncode,fields='pid elapsed_wall CPU_time rss_KiB state',output=result.stdout.strip())
        terminal=out/'process-exit.json'
        active.append(dict(base,phase='numerical_complete_collection_pending' if terminal.exists() else latest['stage'] if latest else 'source_admission',
            wall_seconds=(observed-started).total_seconds(),numeric_started=first['at'] if first else None,
            numeric_wall_seconds=(observed-datetime.datetime.fromisoformat(first['at'])).total_seconds() if first else None,
            completed_scopes=finished_scopes,latest_progress=latest,process=process,
            CPU_growth_not_sufficient_as_numeric_progress=True))
    completed.sort(key=lambda r:r['sequence_id'])
    all_ids=[r['sequence_id'] for r in e.read_ref(e.ref(here/'remaining-original-teacher-scopes-20261029.json'))['complete_supplement_request']['sequences']]
    done={r['sequence_id'] for r in completed}
    report=dict(at=observed.isoformat(),kind='teacher3407_missing_five_scope_progress_snapshot_v1',
        completed=completed,active=active,failed=failed,completed_five_scope_sequences=len(done),
        complete_six_scope_sequence_ids=[r['sequence_id'] for r in completed if r['six_scope_numeric_coverage']],
        remaining_five_scope_sequence_ids=[s for s in all_ids if s not in done],
        five_scope_events=sum(r['events'] for r in completed),batch_plan=e.ref(batch/'plan.json'),
        batch_completion=e.ref(batch/'batch-completion.json') if (batch/'batch-completion.json').exists() else None,
        batch_plans=[e.ref(b/'plan.json') for b in batches],
        batch_completions=[e.ref(b/'batch-completion.json') for b in batches if (b/'batch-completion.json').exists()],
        source_headers_rewritten=False,full46_teacher_admitted=False,priority_training_admitted=False,
        read_only_snapshot=True,task_mutations=0,automatic_retry=False)
    path=here/('five-scope-progress-'+observed.strftime('%Y%m%dT%H%M%S')+'.json');e.write(path,report)
    pointer=here/'latest-five-scope-progress.json'
    if pointer.exists():
        e.write(here/('five-scope-pointer-before-'+observed.strftime('%Y%m%dT%H%M%S')+'.json'),json.loads(pointer.read_bytes()))
    tmp=pointer.with_suffix('.json.new');e.write(tmp,e.ref(path));tmp.replace(pointer)
    print(json.dumps(dict(report=e.ref(path),completed_five_scope_sequences=len(done),complete_six_scope_sequences=report['complete_six_scope_sequence_ids'],
        active=[dict(sequence_id=r['sequence_id'],stage=r['phase'],wall_seconds=r['wall_seconds'],completed_scopes=r['completed_scopes']) for r in active],failed=failed)))


if __name__=='__main__':
    main()
