"""Unexecuted Linux-only final-readback repair; no numerical/model rerun.

Retains the original validator byte-for-byte except its one conflated SHA
assertion. Rechecks both distinct links against the registered inventory.
Requires a new explicit repair grant. Mac must only transport this source.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import sys

ORIGINAL = Path('/candidate')
ROOT = Path('/repair')
TASK = 'ae186234c75d4dc19cbd65964cb958ee'
PRODUCER = 'd0951c264a2e4e20a41c3284757eaea8'
VALIDATOR_SHA = '27d60d47e5005e96e486cf20742a574435187a2c85be5b13877c26dbf55fe909'
COLLECTOR_SHA = 'ef18027bfd105301992abb70175fdb0f330cb1aaf9744adaf7c81b6a172c3954'
ENTRY_SHA = 'f50586f20c6ab11e834de2484df309309ef83991930c4b12a39daba4b3efd1a0'
PRODUCER_SHA = '43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e'
OLD = " assert completed['sha256']==api['final_receipt_sha256']==files[terminal_rel]['sha256']"
NEW = (" assert completed['sha256']==files[terminal_rel]['sha256']\n"
       " assert api['final_receipt_sha256']==files['verification/authorized-unit6-complete.json']['sha256']")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def authority(path):
    grant = json.loads(path.read_bytes())
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == 'V2V-unit6-final-readback-SHA-chain-repair-once'
    assert grant['entry_sha256'] == digest(Path(__file__).read_bytes())
    assert grant['task_id'] == TASK and grant['producer_task_id'] == PRODUCER
    assert type(grant['software_control_count']) is int and grant['software_control_count'] == 1
    assert type(grant['saved_report_readback_count']) is int and grant['saved_report_readback_count'] == 1
    assert grant['automatic_retry'] is False and grant['numeric_or_model_rerun'] is False
    assert grant['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert grant['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    return digest(path.read_bytes())


def source():
    assert sys.platform == 'linux' and not sys.flags.optimize
    path = ORIGINAL / 'validate_unit6_registered_terminal_candidate.py'
    raw = path.read_bytes()
    assert digest(raw) == VALIDATOR_SHA
    text = raw.decode()
    assert text.count(OLD) == 1
    changed = text.replace(OLD, NEW)
    assert changed.replace(NEW, OLD) == text
    assert changed.count(NEW) == 1
    return path, raw, changed


def software_controls(authorization_sha):
    save(ROOT / 'software-controls-once-request.json', {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'authorization_sha256': authorization_sha, 'automatic_retry': False})
    path, raw, changed = source()
    # Exercise the exact two replacement assertions, without invoking any
    # numeric function, reading a real database, or constructing fake reports.
    snippet = compile(NEW.replace('\n ', '\n').lstrip(), str(path), 'exec')
    terminal = 'terminal-proof'
    wrapper = 'verification/authorized-unit6-complete.json'
    def check(api_sha='wrapper-sha', completed_sha='terminal-sha',
              wrapper_sha='wrapper-sha', terminal_sha='terminal-sha'):
        env = {'api': {'final_receipt_sha256': api_sha},
               'completed': {'sha256': completed_sha}, 'terminal_rel': terminal,
               'files': {terminal: {'sha256': terminal_sha}, wrapper: {'sha256': wrapper_sha}}}
        exec(snippet, env)
    check()
    rejected = []
    for name, kwargs in [
        ('API_wrong_wrapper', {'api_sha': 'wrong'}),
        ('completed_wrong_terminal', {'completed_sha': 'wrong'}),
        ('registered_wrapper_mismatch', {'wrapper_sha': 'wrong'}),
        ('registered_terminal_mismatch', {'terminal_sha': 'wrong'}),
        ('swapped_links', {'api_sha': 'terminal-sha', 'completed_sha': 'wrapper-sha'}),
    ]:
        try:
            check(**kwargs)
        except AssertionError:
            rejected.append(name)
        else:
            raise AssertionError('tampered SHA chain admitted: ' + name)
    # Compile the entire source with the original assertions still present;
    # this is not a full real-report validation or scientific acceptance.
    compile(changed, str(path), 'exec')
    proof = {'at': datetime.datetime.now().astimezone().isoformat(),
             'authorization_sha256': authorization_sha,
             'original_validator_sha256': digest(raw),
             'candidate_validator_sha256': digest(changed.encode()),
             'one_distinct_link_positive_passed': True,
             'five_chain_tamper_cases_rejected': rejected,
             'exact_single_replacement_reversible': True,
             'full_source_syntax_passed': True,
             'all_other_original_source_bytes_retained': True,
             'real_report_validation_passed': False,
             'numeric_or_model_executed': False}
    save(ROOT / 'software-controls.json', proof)
    return proof


def execute(authorization_sha):
    controls = json.loads((ROOT / 'software-controls.json').read_bytes())
    assert controls['authorization_sha256'] == authorization_sha
    assert controls['exact_single_replacement_reversible'] is True
    path, original_raw, changed = source()
    assert digest(changed.encode()) == controls['candidate_validator_sha256']
    output = ROOT / 'saved-report-readback-once'
    output.mkdir(exist_ok=False)
    try:
        sys.path.insert(0, str(ORIGINAL))
        collector_path = ORIGINAL / 'collect_unit6_native_registered_once_candidate.py'
        assert digest(collector_path.read_bytes()) == COLLECTOR_SHA
        spec = importlib.util.spec_from_file_location('unchanged_unit6_collector', collector_path)
        collector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collector)
        collector.source_checks()
        from clearml import Task
        independent = Task.get_task(task_id=TASK)
        producer = Task.get_task(task_id=PRODUCER)
        assert str(independent.status) == str(producer.status) == 'completed'
        assert digest(independent.data.script.diff.encode()) == ENTRY_SHA
        assert digest(producer.data.script.diff.encode()) == PRODUCER_SHA
        assert independent.data.last_worker == 'ubuntu26-2:gpu4,5,6,7'
        original_submission = json.loads((collector.U / 'unit6-submission.json').read_bytes())
        assert original_submission['task_id'] == PRODUCER
        assert json.loads(independent.get_parameters()['General/producer_submission_json']) == original_submission
        old_output = ORIGINAL / 'native-independent-registered-readback-once-20261103'
        observation = json.loads((old_output / 'first-observation.json').read_bytes())
        assert observation['task_id'] == TASK and observation['source_task'] == PRODUCER
        assert observation['status'] == 'completed' and observation['automatic_retry'] is False
        registered = observation['registered']
        names = {name for name in independent.artifacts
                 if name == 'retained-native-full-SHA-inventory' or name.startswith('independent-')}
        assert names == set(registered)
        raw = {}
        for name in sorted(names):
            assert Path(name).name == name
            artifact = independent.artifacts[name]
            assert [artifact.url, artifact.size, artifact.hash] == registered[name]
            body = (old_output / (name + '.registered-bytes')).read_bytes()
            assert len(body) == artifact.size and digest(body) == artifact.hash
            raw[name] = body
        candidate = {'__name__': 'unit6_strict_two_link_validator', '__file__': str(path)}
        exec(compile(changed, str(path), 'exec'), candidate)
        units = collector.B / 'V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json'
        result = candidate['validate'](
            task_id=TASK, producer_id=PRODUCER,
            actual_entry_source=independent.data.script.diff.encode(),
            actual_producer_source=producer.data.script.diff.encode(),
            registered_artifact_bytes=raw, execution_units_raw=units.read_bytes(),
            original_source_manifest_raw=(ORIGINAL / 'original-source-manifest-ece23a7a.json').read_bytes(),
            delta_manifest_raw=(ORIGINAL / 'manifest.json').read_bytes())
        independent.reload()
        producer.reload()
        assert str(independent.status) == str(producer.status) == 'completed'
        assert digest(independent.data.script.diff.encode()) == ENTRY_SHA
        assert digest(producer.data.script.diff.encode()) == PRODUCER_SHA
        assert independent.data.last_worker == 'ubuntu26-2:gpu4,5,6,7'
        assert json.loads(independent.get_parameters()['General/producer_submission_json']) == original_submission
        assert names == {name for name in independent.artifacts
                         if name == 'retained-native-full-SHA-inventory' or name.startswith('independent-')}
        assert all([independent.artifacts[name].url, independent.artifacts[name].size,
                    independent.artifacts[name].hash] == registered[name] for name in names)
        assert digest(path.read_bytes()) == digest(original_raw) == VALIDATOR_SHA
        result.update(at=datetime.datetime.now().astimezone().isoformat(),
                      repaired_two_distinct_SHA_links_only=True,
                      original_validator_sha256=VALIDATOR_SHA,
                      candidate_validator_sha256=digest(changed.encode()),
                      authorization_sha256=authorization_sha,
                      all_saved_registered_artifact_SHA_rechecked=True,
                      saved_registered_artifact_count=len(raw),
                      numeric_or_model_rerun=False, source_or_failed_data_deleted=False,
                      automatic_retry=False)
        save(output / 'complete-registered-readback.json', result)
        print(json.dumps(result), flush=True)
    except BaseException as error:
        save(output / 'failure.json', {'at': datetime.datetime.now().astimezone().isoformat(),
                                      'error_type': type(error).__name__,
                                      'automatic_retry': False, 'preserved': True})
        raise


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('--authorization', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--software-controls-once', action='store_true')
    mode.add_argument('--read-existing-reports-once', action='store_true')
    args = parser.parse_args()
    authorization_sha = authority(args.authorization)
    if args.software_controls_once:
        software_controls(authorization_sha)
    else:
        execute(authorization_sha)


if __name__ == '__main__':
    main()
