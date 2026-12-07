"""Supervise the unchanged, already authorized first rank2 source read.

Default is a local check. Execution additionally needs a SHA-bound qualified
rank4 handoff and successful prior child exit. The approved reader repeats
fresh resource/registration admission. No retry, model execution or deletion.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent.parent / 'teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916'
EXECUTION = HERE / 'first-rank2-execution'
ENTRY_SHA = '7019c4f9bd9ddb6a7bb0d1b14762777d1005f8e8dbacfc44f5fe3dc8e9c591fc'
AUTH_SHA = 'd74011bae5a55c17cec71b1536bec6fff30402e473b3f58ed389427b86f93adf'
EXPECTED_STATES = {'5': 'complete', '3': 'complete', '7': 'complete', '4': 'complete', '2': 'not_started'}


def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def require_ready(value):
    assert value['decision'] == {'next_rank': 2}
    assert value['source_states_after_qualified_retry_only'] == EXPECTED_STATES
    assert value['qualified_rank7_replacement'] is not None
    assert value['original_grant_entry_and_contracts_unchanged'] is True
    assert value['source_transfer_started'] is False
    assert value['remote_operations'] is False
    assert value['numeric_execution'] is False


def require_predecessor_exit(start, end):
    assert start['entry_sha256'] == ENTRY_SHA
    assert type(start['PID']) is int and start['PID'] > 0
    assert start['numeric_execution'] is False
    assert end['started'] == start['at']
    assert datetime.datetime.fromisoformat(end['finished']) >= datetime.datetime.fromisoformat(start['at'])
    assert type(end['exit_code']) is int and end['exit_code'] == 0
    assert end['numeric_execution'] is False and end['automatic_retry'] is False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--handoff', type=Path, required=True)
    ap.add_argument('--handoff-sha256', required=True)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    assert not sys.flags.optimize
    handoff_ref = ref(args.handoff)
    assert handoff_ref['sha256'] == args.handoff_sha256
    handoff = json.loads(args.handoff.read_bytes())
    assert ref(OLD / 'read_batch_once.py')['sha256'] == ENTRY_SHA
    grant = OLD / 'direct-human-five-batch-source-read-once-authorization.json'
    assert ref(grant)['sha256'] == AUTH_SHA
    sys.path.insert(0, str(OLD))
    import read_batch_once as source
    contract, _, _ = source.bindings(2)
    source.authorization(grant, AUTH_SHA, 2, contract)
    try:
        require_ready(handoff)
    except (AssertionError, KeyError):
        if args.execute:
            raise
        print(json.dumps(dict(ready=False, decision=handoff.get('decision'),
            source_transfer_started=False, remote_operations=False, numeric_execution=False)))
        return
    for proof in handoff['prior_original_receipts']:
        assert ref(proof['path'])['sha256'] == proof['sha256']
    for proof in handoff['qualified_rank7_replacement'].values():
        assert ref(proof['path'])['sha256'] == proof['sha256']
    assert not EXECUTION.exists()
    assert not (OLD / 'rank2-attempt-consumed.json').exists()
    assert not (source.BASE / 'teacher1337-remaining23-rank2-source-once-20261028').exists()
    prior_exit = HERE / 'first-rank4-execution/actual-child-exit.json'
    prior_start = HERE / 'first-rank4-execution/actual-child-start.json'
    require_predecessor_exit(json.loads(prior_start.read_bytes()), json.loads(prior_exit.read_bytes()))
    if not args.execute:
        print(json.dumps(dict(ready=True, rank=2, source_transfer_started=False,
            remote_operations=False, numeric_execution=False,
            fresh_resource_and_registration_admission_still_required=True)))
        return
    # Read-only prerequisite observation. No output claim or transfer exists yet.
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'lbin@10.100.35.112', 'docker inspect rbf-original1337-first0037-cache-numeric-20261028-numeric'],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0
    container = json.loads(result.stdout)[0]
    assert container['Id'] == 'e9d08310bf4e7181de2dd56d952092d03df5e34eb84ce107854e2d15efe8bbd5'
    state = container['State']
    assert state['Status'] == 'exited' and not state['Running'] and state['ExitCode'] == 0
    # Recheck the SHA-bound handoff immediately before the exclusive once claim.
    assert ref(args.handoff) == handoff_ref
    EXECUTION.mkdir()
    save(EXECUTION / 'claim.json', dict(at=now(), rank=2, handoff=handoff_ref,
        entry=ref(OLD / 'read_batch_once.py'), authorization=ref(grant),
        prior_rank4_child_start=ref(prior_start), prior_rank4_child_exit=ref(prior_exit), prerequisite0037_state=state,
        automatic_retry=False, numeric_execution=False))
    started = now()
    with (EXECUTION / 'source.stdout.log').open('xb') as stdout, (EXECUTION / 'source.stderr.log').open('xb') as stderr:
        child = subprocess.Popen([sys.executable, '-B', '-u', str(OLD / 'read_batch_once.py'),
            '--rank', '2', '--authorization', str(grant), '--authorization-sha256', AUTH_SHA],
            stdout=stdout, stderr=stderr)
        save(EXECUTION / 'actual-child-start.json', dict(at=started, PID=child.pid,
            entry_sha256=ENTRY_SHA, numeric_execution=False))
        code = child.wait()
    save(EXECUTION / 'actual-child-exit.json', dict(started=started, finished=now(),
        exit_code=code, signal=(-code if code < 0 else None),
        automatic_retry=False, numeric_execution=False))
    if code:
        raise SystemExit(code)
    assert ref(OLD / 'read_batch_once.py')['sha256'] == ENTRY_SHA
    print(json.dumps(dict(rank=2, entry_exit_code=0, source_only=True)), flush=True)


if __name__ == '__main__':
    main()
