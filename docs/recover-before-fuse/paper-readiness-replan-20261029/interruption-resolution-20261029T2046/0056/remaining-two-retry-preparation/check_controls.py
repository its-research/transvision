"""Synthetic authorization/terminal tests and real read-only source admission.

Never call either numerical oracle. Synthetic reports are not experiment evidence.
All control artifacts are retained in a uniquely named directory.
"""
import copy
import datetime
import json
import os
from pathlib import Path
import sys

import run_remaining_two_once as worker
import supervise_remaining_two_once as supervisor


def main():
    root = worker.HERE / ('controls-' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f'))
    root.mkdir(); checks = []
    def passed(name):
        checks.append({'name': name, 'passed': True})
    def reject(name, callback):
        try:
            callback()
        except (AssertionError, ValueError, KeyError, FileExistsError):
            passed(name)
        else:
            raise AssertionError(name + ': invalid value admitted')
    grant = dict(action=worker.ACTION, release_sha256='a'*64, approved=True, attempt_limit=1,
        human_authorization={'answer': 'SYNTHETIC ONLY', 'message_or_question_id': 'CONTROL'},
        sequence_id='0056', events=188, scopes=list(worker.SCOPES), semantic_ATOL_RTOL=[1e-8,1e-8],
        publish_or_transfer=False, modify_remote_tasks=False)
    worker.validate_authorization(grant, 'a'*64); passed('synthetic exact authorization')
    for key, bad in [('action','another-task'), ('release_sha256','b'*64), ('approved',False),
                     ('attempt_limit',2), ('sequence_id','0066'), ('events',187),
                     ('scopes',['fresh_state']), ('semantic_ATOL_RTOL',[1e-4,1e-4]),
                     ('publish_or_transfer',True), ('modify_remote_tasks',True)]:
        value = copy.deepcopy(grant); value[key] = bad
        reject('reject authorization ' + key, lambda value=value: worker.validate_authorization(value,'a'*64))
    for key in ('answer','message_or_question_id'):
        value = copy.deepcopy(grant); value['human_authorization'][key] = ''
        reject('reject missing human ' + key, lambda value=value: worker.validate_authorization(value,'a'*64))
    stages = {k:{'report':{'synthetic':k}} for k in worker.SCOPES}
    rows = []
    for scope in worker.SCOPES:
        for event in ('scope_begin','scope_end'):
            row = dict(sequence_id='0056',stage=scope,wall_seconds=1,CPU_seconds=1,progress={'event':event})
            if event == 'scope_end':
                row['progress']['report'] = stages[scope]
            rows.append(row)
    worker.validate_progress(rows,stages); passed('exact begin/end and scope-report binding')
    reject('missing end rejected',lambda:worker.validate_progress(rows[:-1],stages))
    reject('scope order reversal rejected',lambda:worker.validate_progress(list(reversed(rows)),stages))
    changed = copy.deepcopy(rows); changed[1]['progress']['report'] = {'report':{'wrong':'sha'}}
    reject('scope end wrong report rejected',lambda:worker.validate_progress(changed,stages))
    release = {'synthetic': True}
    for name, code, expected in [('success', 'print("synthetic success")', 0),
            ('python_failure', 'raise RuntimeError("synthetic error")', 1),
            ('signal_exit', 'import os,signal;os.kill(os.getpid(),signal.SIGTERM)', -15)]:
        out = root / name; out.mkdir()
        command = [sys.executable, '-B', '-c', code]
        terminal = supervisor.supervise_child(command, out, release, {'synthetic': True})
        assert terminal['exit_code'] == expected
        assert terminal['CPU_seconds'] >= 0 and terminal['wall_seconds'] >= 0
        assert terminal['automatic_retry'] is False
        assert terminal['signal'] == (15 if expected == -15 else None)
        assert worker.read(worker.ref(out/'process-exit.json')) == terminal
        assert worker.ref(terminal['stdout_stderr']['path']) == terminal['stdout_stderr']
        passed('outer wait4 persists ' + name)
        reject('refuse overwrite ' + name, lambda out=out: worker.write(out/'process-exit.json',{}))
    # This is input/source admission only. It never invokes verify_database.
    runner, context, values, refs, proof, database = worker.active_contract()
    passed('real preserved reports and complete database SHA')
    modules, cache = worker.admit_cache_and_load(runner, context)
    old_cache = worker.read(worker.ref(Path(database['path']).parent/'cache-environment-readback.json'))
    worker.validate_cache(cache, context, old_cache)
    assert modules['fresh_state'].ATOL == modules['fresh_state'].RTOL == 1e-8
    assert modules['action'].ATOL == modules['action'].RTOL == 1e-8
    passed('real complete original cache members and numerical environment')
    # Frozen validation logic exercised on explicitly synthetic missing reports.
    fresh = dict(sequence='0056',events=188,database_sha256=database['sha256'],
        atol=1e-8,rtol=1e-8,stored_states_and_chosen_outputs_checked=True,states=1)
    action = dict(events=188,database_sha256=database['sha256'],atol=1e-8,rtol=1e-8,
        all_selected_actions_raw_support_legal=True,bounded_search_gap_and_shared_budget_verified=True,
        action_domain_not_restricted_to_retained_posterior=True,own_selected_state_export_verified=True)
    joined = dict(values,fresh_state=fresh,action=action)
    runner.validate(joined,context); passed('frozen join synthetic structure control only')
    for scope, field, bad in [('fresh_state','events',187),('fresh_state','database_sha256','b'*64),
            ('fresh_state','stored_states_and_chosen_outputs_checked',False),('fresh_state','states',0),
            ('fresh_state','rtol',1e-4),('action','bounded_search_gap_and_shared_budget_verified',False),
            ('action','own_selected_state_export_verified',False)]:
        candidate = copy.deepcopy(joined); candidate[scope][field] = bad
        reject('reject joined '+scope+'/'+field, lambda candidate=candidate: runner.validate(candidate,context))
    import check_collector_controls
    checks.extend(check_collector_controls.check(runner,context,values,refs,proof,database,cache,fresh,action))
    assert not worker.OUTPUT.exists() and not (worker.HERE/'attempt-consumed.json').exists()
    assert 'torch' not in sys.modules
    receipt = dict(at=worker.now(), checks=checks, count=len(checks), all_passed=True,
        actual_database=database, actual_reused_report_refs=refs,
        actual_cache_member_count=cache['raw_member_count'],actual_cache_member_bytes=cache['raw_member_bytes'],
        cache_environment=cache, synthetic_reports_not_saved_as_numeric_results=True,
        original_fresh_state_or_action_invoked=False, retry_executed=False,
        scientific_acceptance=False, original_failure_cause_unresolved=True,
        files=[worker.ref(__file__),worker.ref(worker.__file__),worker.ref(supervisor.__file__),worker.ref(check_collector_controls.__file__)])
    worker.write(root/'controls.json',receipt)
    print(json.dumps({'controls':worker.ref(root/'controls.json'),'count':len(checks),
        'cache_members':cache['raw_member_count'],'retry_executed':False}))


if __name__ == '__main__':
    main()
