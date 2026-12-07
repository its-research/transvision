"""Run the already approved, unchanged first rank4 source read exactly once."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent.parent / 'teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916'
EXECUTION = HERE / 'first-rank4-execution'
HANDOFF = HERE / 'handoff-check-20261030T012133413150.json'
HANDOFF_SHA = 'd165d220434e6919e2b2176740d7e3676c54916f35ca9d746c65459140fd8928'
ENTRY_SHA = '7019c4f9bd9ddb6a7bb0d1b14762777d1005f8e8dbacfc44f5fe3dc8e9c591fc'
AUTH_SHA = 'd74011bae5a55c17cec71b1536bec6fff30402e473b3f58ed389427b86f93adf'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    with p.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def main():
    assert not sys.flags.optimize
    assert sha(HANDOFF) == HANDOFF_SHA
    handoff = json.loads(HANDOFF.read_bytes())
    assert handoff['decision'] == {'next_rank': 4}
    assert handoff['source_states_after_qualified_retry_only'] == {'5': 'complete', '3': 'complete', '7': 'complete', '4': 'not_started', '2': 'not_started'}
    for proof in handoff['prior_original_receipts']:
        assert sha(Path(proof['path'])) == proof['sha256']
    replacement = handoff['qualified_rank7_replacement']
    for proof in replacement.values():
        assert sha(Path(proof['path'])) == proof['sha256']
    assert sha(OLD / 'read_batch_once.py') == ENTRY_SHA
    grant = OLD / 'direct-human-five-batch-source-read-once-authorization.json'
    assert sha(grant) == AUTH_SHA
    sys.path.insert(0, str(OLD))
    import read_batch_once as source
    contract, _, _ = source.bindings(4)
    source.authorization(grant, AUTH_SHA, 4, contract)
    assert not (OLD / 'rank4-attempt-consumed.json').exists()
    assert not (source.BASE / 'teacher1337-remaining23-rank4-source-once-20261028').exists()
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'lbin@10.100.35.112', 'docker inspect rbf-original1337-first0037-cache-numeric-20261028-numeric'],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0
    container = json.loads(result.stdout)[0]
    assert container['Id'] == 'e9d08310bf4e7181de2dd56d952092d03df5e34eb84ce107854e2d15efe8bbd5'
    state = container['State']
    assert state['Status'] == 'exited' and not state['Running'] and state['ExitCode'] == 0
    EXECUTION.mkdir()
    save(EXECUTION / 'claim.json', {'at': now(), 'rank': 4, 'entry_sha256': ENTRY_SHA,
        'authorization_sha256': AUTH_SHA, 'handoff_sha256': HANDOFF_SHA, '0037_ID': container['Id'],
        '0037_State': state, 'automatic_retry': False, 'numeric_execution': False})
    started = now()
    with (EXECUTION / 'source.stdout.log').open('xb') as stdout, (EXECUTION / 'source.stderr.log').open('xb') as stderr:
        child = subprocess.Popen([sys.executable, '-B', '-u', str(OLD / 'read_batch_once.py'),
            '--rank', '4', '--authorization', str(grant), '--authorization-sha256', AUTH_SHA],
            stdout=stdout, stderr=stderr)
        save(EXECUTION / 'actual-child-start.json', {'at': started, 'PID': child.pid,
            'entry_sha256': ENTRY_SHA, 'numeric_execution': False})
        code = child.wait()
    save(EXECUTION / 'actual-child-exit.json', {'started': started, 'finished': now(),
        'exit_code': code, 'automatic_retry': False, 'numeric_execution': False})
    if code:
        raise SystemExit(code)
    assert sha(OLD / 'read_batch_once.py') == ENTRY_SHA
    print(json.dumps({'rank': 4, 'entry_exit_code': code, 'source_only': True}), flush=True)


if __name__ == '__main__':
    main()
