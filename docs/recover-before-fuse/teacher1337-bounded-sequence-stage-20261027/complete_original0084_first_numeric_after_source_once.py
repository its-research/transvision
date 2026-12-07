"""Complete original teacher1337/0084 first attempt after full source readback.

No source retry, numerical retry, optimized3407 pilot, new limits or A100 change.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = P/'rank2-sequence0084-original-source-preparation'
MAKER = P/'prepare_sequence0084_only_after_complete_source.py'
MAKER_SHA = '99a26a26ba63c9241073ea8358a34a2dc85474d654682dbb6595894bfd7f0355'
LOCAL = P/'sequence0084-original-raw-numeric-preparation'
CONTROLLER = P/'original_raw_teacher_sequence0084_first_attempt.py'
COLLECTORS = [
    ('complete-rank2-sequence0084-source-readback-observed-exit.json',
     BASE/'teacher1337-rank2-sequence0084-source-readback-20261028T0225',
     25829, 'collect_rank2_sequence0084_source_once.py'),
    ('complete-rank2-sequence0084-source-compressed-readback-observed-exit.json',
     BASE/'teacher1337-rank2-sequence0084-source-readback-compressed-20261028T0248',
     27600, 'collect_rank2_sequence0084_source_compressed_once.py'),
]


def now():
    return datetime.datetime.now().astimezone().isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def source_state():
    rows = []
    for terminal_name, directory, pid, script in COLLECTORS:
        terminal = SOURCE/terminal_name
        receipt = directory/'sequence0084-original-source-terminal-readback.json'
        result = subprocess.run(['ps','-p',str(pid),'-o','command='],
                                capture_output=True, text=True)
        live = result.returncode == 0 and script in result.stdout
        code = json.loads(terminal.read_bytes())['observed_collector_exit_code'] if terminal.exists() else None
        rows.append({'terminal': str(terminal), 'receipt': str(receipt),
                     'observed_collector_exit_code': code,
                     'complete_receipt_present': receipt.exists(),
                     'existing_collector_PID': pid, 'actual_same_collector_live': live})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    assert sha(MAKER) == MAKER_SHA
    state = source_state()
    if args.preflight_only:
        print(json.dumps({'maker_source_SHA_passed': True, 'sources': state,
                          'numeric_started': False, 'contract_built': False,
                          'no_new_source_or_scientific_attempt': True}))
        return
    out = args.output
    assert out and out.is_absolute() and out.is_relative_to(BASE) and not out.exists()
    assert not any(p.is_symlink() for p in (out,*out.parents))
    assert not LOCAL.exists() and not CONTROLLER.exists()
    assert any(r['actual_same_collector_live'] or
               (r['complete_receipt_present'] and r['observed_collector_exit_code'] == 0)
               for r in state), 'Observe existing sources; never relaunch them'
    save(P/'complete-original0084-first-numeric-after-source-once.json', {
        'at': now(), 'PID': os.getpid(), 'entry_sha256': sha(Path(__file__)),
        'maker_sha256': MAKER_SHA, 'output': str(out),
        'scope': 'original teacher1337 sequence0084 first frozen independent attempt',
        'teacher3407_optimized_pilot_authority_used': False,
        'source_restarted': False, 'numerical_retry': False})
    out.mkdir()
    failure = None
    controller_sha = None

    def stage(label, argv):
        assert sha(MAKER) == MAKER_SHA
        if controller_sha:
            assert sha(CONTROLLER) == controller_sha
        started = time.monotonic()
        with (out/(label+'.log')).open('x') as log:
            child = subprocess.Popen([sys.executable,'-u',*map(str,argv)],
                                     stdout=log, stderr=subprocess.STDOUT)
            save(out/(label+'-started.json'), {'at': now(), 'PID': child.pid,
                                              'argv': list(map(str,argv))})
            while True:
                try:
                    code = child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    print(json.dumps({'at': now(), 'stage': label,
                                      'same_child_PID': child.pid}), flush=True)
        save(out/(label+'-observed-exit.json'), {
            'at': now(), 'observed_exit_code': code,
            'wall_seconds': time.monotonic()-started, 'automatic_retry': False})
        assert code == 0, label+' failed; retain evidence, do not retry'

    try:
        while True:
            state = source_state()
            print(json.dumps({'at': now(), 'stage': 'waiting_existing_full_source_readback',
                              'source_collectors': state, 'numeric_started': False}), flush=True)
            if any(r['complete_receipt_present'] and r['observed_collector_exit_code'] == 0 for r in state):
                break
            assert not all(r['observed_collector_exit_code'] is not None for r in state), 'Both source attempts terminal without a complete success; preserve results'
            time.sleep(60)
        stage('prepare-source-bound-first-attempt', [MAKER])
        parity = json.loads((LOCAL/'preparation-source-parity.json').read_bytes())
        assert parity['inverse_source_identifier_and_event_count_replacement_byte_exact']
        assert parity['original_frozen_six_numerical_oracles_changed'] is False
        assert parity['numeric_started'] is False
        controller_sha = parity['source_bound_controller_sha256']
        assert sha(CONTROLLER) == controller_sha
        stage('full-original-input-preflight', [CONTROLLER,'deploy-preflight','--sequence','0084'])
        stage('first-original-numerical-launch', [CONTROLLER,'launch','--sequence','0084'])
        # Source and numerical launch routines have exclusive first-attempt claims.
        import importlib.util
        spec = importlib.util.spec_from_file_location('observe_same_original0084',CONTROLLER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        case = module.config('0084')
        observation_number = 0
        while True:
            assert sha(CONTROLLER) == controller_sha
            try:
                observation = module.observe(case, out/('same-container-'+str(observation_number)+'.json'))
                observation_number += 1
            except (RuntimeError, subprocess.SubprocessError) as error:
                print(json.dumps({'at': now(), 'same_container_observation_unavailable': type(error).__name__,
                                  'container': case['container'], 'numerical_restarted': False}), flush=True)
                time.sleep(60)
                continue
            print(json.dumps({'at': now(), 'same_container': case['container'],
                              'running': observation['container_state']['Running'],
                              'CPU_total_seconds': observation['CPU_total_seconds'],
                              'terminal': observation['terminal']}), flush=True)
            if observation['terminal'] is not None and not observation['container_state']['Running']:
                break
            time.sleep(60)
        stage('terminal-output-full-SHA-readback', [CONTROLLER,'collect','--sequence','0084',
                                                   '--output',out/'collection'])
        receipt = out/'collection/sequence0084-original-six-oracle-terminal-readback.json'
        checked = json.loads(receipt.read_bytes())
        assert checked['original_six_numeric_oracles_passed']
        assert checked['all_attempt_files_full_SHA_readback'] and checked['actual_supervisor_container_exit_code'] == 0
        save(out/'component-six-oracle-readback-complete.json', {
            'at': now(), 'receipt': str(receipt), 'receipt_sha256': sha(receipt),
            'sequence': '0084', 'seed': 1337,
            'original_postcondition_and_source_aware_full_cohort_audit_still_required': True,
            'factor_reference_parity_accepted': False, 'full46_accepted': False,
            'full_A_K_complete': False, 'automatic_retry': False})
    except Exception as error:
        failure = {'type': type(error).__name__, 'reason': str(error)}
        raise
    finally:
        save(out/'pipeline-terminal.json', {'at': now(), 'failure': failure,
                                           'source_restarted': False, 'numerical_retried': False,
                                           'teacher3407_modified': False, 'full_A_K_complete': False})


if __name__ == '__main__':
    main()
