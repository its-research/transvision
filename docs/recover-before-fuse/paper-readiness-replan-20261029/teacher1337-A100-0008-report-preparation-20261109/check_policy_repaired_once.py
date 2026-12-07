"""Single synthetic control run; no ClearML connection or actual policy reads."""
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path
import sys
import dispatch_policy_once as d
import collect_policy_repaired_once as c
from probe_namespace_policy_readonly import PATHS, selected_status


def rejects(function, value, changes):
    for key, bad in changes.items():
        item = copy.deepcopy(value)
        item[key] = bad
        try:
            function(item)
        except (AssertionError, KeyError):
            continue
        raise AssertionError('accepted mutated ' + key)
    return len(changes)


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    root = Path(__file__).resolve().parent
    out = root / 'policy-repaired-controls-once'
    out.mkdir(exist_ok=False)
    result = dict(started=datetime.datetime.now().astimezone().isoformat(),
        Task_created=False, actual_probe_run=False)
    try:
        names = ['probe_namespace_policy_readonly.py', 'dispatch_policy_once.py',
                 'collect_policy_repaired_once.py', 'check_policy_repaired_once.py']
        result['files'] = {}
        for name in names:
            raw = (root / name).read_bytes()
            ast.parse(raw)
            result['files'][name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        grant = dict(approved=True, actual_human_reply='SYNTHETIC ONLY',
            scope='0008-A100-policy-readonly-once', entry_sha256=d.SHA, entry_bytes=3996,
            API=d.API, destination=d.DEST, attempts=1, automatic_retry=False,
            numerical_execution=False, extra_privileges=False, modify_existing_tasks=False)
        d.authority(grant)
        bad = {k: (False if k == 'approved' else '' if k == 'actual_human_reply'
               else True if type(v) is bool else 2 if type(v) is int else 'wrong') for k, v in grant.items()}
        result['grant_rejections'] = rejects(d.authority, grant, bad)
        worker = '10.100.34.18-A100:gpu4,5,6,7'
        report = dict(task_id='synthetic', worker=worker, entry_sha256=d.SHA,
            numerical_execution=False, namespace_operation=False, extra_privileges=False,
            model_or_database_read=False, existing_tasks_modified=False, automatic_retry=False,
            status='readonly_observation_complete', isolation_admitted=False,
            precise_denial_cause_proven=False, status_fields=dict(Seccomp='2', CapEff='0'),
            policy_files={p: dict(available=False, errno=2) for p in PATHS},
            gpus=[dict(uuid=str(i), minor=i, name='A100') for i in range(4, 8)])
        check = lambda r: c.validate(r, 'synthetic', worker)
        check(report)
        bad = dict(task_id='bad', worker='bad', entry_sha256='bad', numerical_execution=True,
            namespace_operation=True, extra_privileges=True, model_or_database_read=True,
            existing_tasks_modified=True, automatic_retry=True, status='failed',
            isolation_admitted=True, precise_denial_cause_proven=True,
            status_fields=dict(Seccomp='2', CapEff='0', other='forbidden'), policy_files={}, gpus=[])
        result['report_rejections'] = rejects(check, report, bad)
        assert selected_status('Name: ignored\nSeccomp: 2\nCapEff: 0\nSecret: ignored') == dict(Seccomp='2', CapEff='0')
        result.update(status='synthetic_passed', scientific_acceptance=False)
    except BaseException as exc:
        result.update(status='failed_preserve_no_retry', error=repr(exc))
        raise
    finally:
        (out / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
