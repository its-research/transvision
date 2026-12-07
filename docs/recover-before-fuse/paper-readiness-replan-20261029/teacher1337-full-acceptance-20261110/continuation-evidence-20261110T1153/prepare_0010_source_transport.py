"""Linux-only protocol controls and preparation; no real source transfer."""
from pathlib import Path
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    controls = ROOT / '0010-source-transport-controls-once'
    controls.mkdir(exist_ok=False)
    receiver = load('source_receiver_candidate', ROOT / 'verify_original7_once.py')
    client = load('byte_transport_client', ROOT / 'opaque_source_client.py')
    for path in [ROOT / 'verify_original7_once.py', ROOT / 'opaque_source_client.py']:
        compile(path.read_bytes(), str(path), 'exec')
    names = ['audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
             'resources.json', 'sequence-0.sqlite', 'timings.json']
    payloads = [bytes([i + 31]) * (i + 1) for i in range(7)]
    payload = b''.join(payloads)
    files = [dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
             for name, raw in zip(names, payloads)]
    completed = []
    assert receiver.read_seven(io.BytesIO(payload), files, lambda i, r: completed.append((i, r))) == files
    assert len(completed) == 7
    refused = []
    def rejects(name, data, rows):
        try:
            receiver.read_seven(io.BytesIO(data), rows, lambda i, r: None)
        except (AssertionError, ValueError):
            refused.append(name)
        else:
            raise AssertionError('Must reject ' + name)
    consumed = 0
    for i, raw in enumerate(payloads):
        consumed += len(raw)
        rejects('truncated_file_' + str(i), payload[:consumed - 1], files)
        changed = [dict(row) for row in files]
        changed[i]['sha256'] = '0' * 64
        rejects('wrong_SHA_file_' + str(i), payload, changed)
    rejects('trailing_byte', payload + b'!', files)
    rejects('duplicate_path', payload, [dict(row, path='repeated') for row in files])
    rejects('missing_member', payload, files[:-1])
    changed = [dict(row) for row in files]
    changed[3]['bytes'] = True
    rejects('bool_size', payload, changed)
    # Exercise the full client with real small local child processes replacing
    # SSH, including a nonzero exit and a post-transfer source mutation.
    client_cases = []
    popen = subprocess.Popen
    old_argv = sys.argv
    old_root = client.NEW_REPO
    try:
        for case in ('success', 'nonzero_exit', 'source_changed'):
            test = controls / case
            test.mkdir()
            client.NEW_REPO = test
            source = test / 'source'
            source.mkdir()
            rows = []
            for name, raw in zip(names, payloads):
                path = source / name
                path.write_bytes(raw)
                rows.append(dict(path=str(path), bytes=len(raw)))
            plan = dict(host=client.HOST, sequence='0010', files=rows,
                        Mac_SHA_or_numeric_computation=False,
                        remote_argv=['python3', str(receiver.ROOT / 'verify_original7_once.py'),
                                     str(receiver.ROOT / 'source7-plan-0010.json'), 'a' * 64,
                                     str(receiver.ROOT / 'source7-0010-once')])
            plan_path = test / 'plan.json'
            save(plan_path, plan)
            output = test / 'docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-full-acceptance-20261110/attempt'
            output.parent.mkdir(parents=True)
            program = 'import sys; from pathlib import Path; b=sys.stdin.buffer.read(); assert b==' + repr(payload) + ';'
            if case == 'source_changed':
                program += 'Path(' + repr(str(source / names[0])) + ').write_bytes(b"changed");'
            program += 'sys.exit(' + ('23' if case == 'nonzero_exit' else '0') + ')'
            def redirected_popen(command, **kwargs):
                assert command[:6] == ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', client.HOST]
                return popen([sys.executable, '-c', program], **kwargs)
            subprocess.Popen = redirected_popen
            sys.argv = ['opaque_source_client.py', '--plan', str(plan_path), '--output', str(output)]
            error = None
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    client.main()
            except AssertionError as exc:
                error = type(exc).__name__
            terminal = json.loads((output / 'actual-client-terminal.json').read_bytes())
            assert terminal['actual_client_exit_code'] == (23 if case == 'nonzero_exit' else 0)
            assert terminal['source_metadata_stable'] is (case != 'source_changed')
            assert (output / 'failure.json').exists() is (case != 'success')
            assert (error is None) is (case == 'success')
            client_cases.append(dict(case=case, actual_local_child_exit=terminal['actual_client_exit_code'],
                                     expected_rejection=(case != 'success'), passed=True,
                                     real_SSH_or_teacher_data_used=False))
            subprocess.Popen = popen
    finally:
        subprocess.Popen = popen
        client.NEW_REPO = old_root
        sys.argv = old_argv
    imports = [n for n in ast.walk(ast.parse((ROOT / 'opaque_source_client.py').read_bytes()))
               if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any(x in ast.dump(n) for n in imports for x in ('hashlib', 'sqlite', 'numpy', 'torch'))
    prep_path = ROOT / '0010-original7-source-preparation.json'
    assert sha(prep_path) == receiver.PREP_SHA
    prep = json.loads(prep_path.read_bytes())
    assert len(prep['original_files']) == 7 and prep['total_bytes'] == 8027768999
    plan = dict(sequence='0010', files=prep['original_files'],
                source_preparation_SHA256=receiver.PREP_SHA,
                Mac_SHA_or_numeric_computation=False,
                source_protocol='original_failed_six_checks_plus_completed_factor_repair',
                actual_user_instruction='继续完成teacher1337的全部验收，先收口0094并更新合格索引，再推进剩余22个序列。',
                actual_index24_and_external_readback_required_before_receiver_starts=True,
                source_transfer_started=False, automatic_retry=False)
    remote_plan = ROOT / 'source7-plan-0010.json'
    save(remote_plan, plan)
    client_plan = dict(host=client.HOST, sequence='0010', files=prep['original_files'],
                       Mac_SHA_or_numeric_computation=False,
                       remote_argv=['python3', str(ROOT / 'verify_original7_once.py'), str(remote_plan),
                                    sha(remote_plan), str(ROOT / 'source7-0010-once')])
    save(ROOT / 'source7-client-plan-0010.json', client_plan)
    result = dict(receiver_success_case=True, receiver_negative_cases=refused,
                  real_local_child_client_cases=client_cases,
                  source_plan_SHA256=sha(remote_plan), client_plan_SHA256=sha(ROOT / 'source7-client-plan-0010.json'),
                  receiver_SHA256=sha(ROOT / 'verify_original7_once.py'),
                  client_SHA256=sha(ROOT / 'opaque_source_client.py'),
                  real_source_transfer_started=False, numerical_execution=False,
                  Mac_SHA_or_numeric_computation=False)
    save(ROOT / '0010-source-transport-preparation.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
