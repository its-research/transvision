"""Audit the existing0077 first attempt after its actual terminal readback only."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PIPELINE = BASE/'teacher1337-original0077-first-numeric-after-source-20261028T0610'
AUDITOR = P/'postcheck_original_raw_completed.py'
AUDITOR_SHA = '888fc77b8f273d26b0079460a8350c6d65f730a1597dacf98626c564490c97ed'
OUTPUT = PIPELINE/'original0077-complete-source-and-frozen-postconditions.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2)
        stream.write('\n')


def main():
    assert sha(AUDITOR) == AUDITOR_SHA and PIPELINE.is_dir() and not OUTPUT.exists()
    checks = json.loads((P/'original-raw-postcheck-real-report-integrity-controls-20261028.json').read_bytes())
    assert checks['checks_passed'] == 11 and checks['entry_sha256'] == AUDITOR_SHA
    for sid in ('0078','0087'):
        positive = json.loads((P/f'original-raw-generic-audit-positive{sid}-20261028.json').read_bytes())
        assert positive['complete_scoped_six_oracle_source_postcheck_passed'] is True
        assert positive['numeric_oracles_reexecuted'] is False
    parent = json.loads((P/'complete-original0077-first-numeric-after-source-once.json').read_bytes())
    assert Path(parent['output']) == PIPELINE
    save(P/'postcheck-original0077-after-current-pipeline-once.json', {
        'at': datetime.datetime.now().astimezone().isoformat(), 'PID': os.getpid(),
        'auditor_sha256': AUDITOR_SHA, 'pipeline_PID': parent['PID'],
        'pipeline': str(PIPELINE), 'source_or_numeric_attempt_started': False,
        'no_optimized_teacher3407_authority_used': True, 'automatic_retry': False})
    while True:
        terminal = PIPELINE/'pipeline-terminal.json'
        actual = subprocess.run(['ps','-p',str(parent['PID']),'-o','command='],
                                capture_output=True,text=True)
        live = actual.returncode == 0 and 'complete_original0077_first_numeric_after_source_once.py' in actual.stdout and str(PIPELINE) in actual.stdout
        print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),
                          'same_pipeline_PID':parent['PID'], 'actual_pipeline_live':live,
                          'terminal_present':terminal.exists(), 'numeric_restarted':False}),flush=True)
        if terminal.exists():
            result = json.loads(terminal.read_bytes())
            if result['failure'] is not None:
                save(PIPELINE/'postcheck-held-upstream-failure.json', {
                    'upstream_failure':result['failure'],'audit_started':False,
                    'numerical_retried':False,'full_A_K_complete':False})
                return
            break
        if not live:
            save(PIPELINE/'postcheck-held-pipeline-handle-missing.json', {
                'pipeline_handle_missing':True,'numerical_container_state_not_inferred':True,
                'audit_started':False,'numerical_restarted':False})
            return
        time.sleep(60)
    assert sha(AUDITOR) == AUDITOR_SHA
    observed = json.loads((PIPELINE/'terminal-output-full-SHA-readback-observed-exit.json').read_bytes())
    assert observed['observed_exit_code'] == 0
    component = json.loads((PIPELINE/'component-six-oracle-readback-complete.json').read_bytes())
    assert sha(Path(component['receipt'])) == component['receipt_sha256']
    with (PIPELINE/'original-source-postcheck.log').open('x') as log:
        result = subprocess.run([sys.executable,'-u',str(AUDITOR),'--sequence','0077',
                                 '--collected',str(PIPELINE/'collection'),
                                 '--output',str(OUTPUT)],stdout=log,stderr=subprocess.STDOUT)
    save(PIPELINE/'original-source-postcheck-observed-exit.json', {
        'at':datetime.datetime.now().astimezone().isoformat(),
        'actual_postcheck_exit_code':result.returncode,'numeric_oracles_reexecuted':False,
        'automatic_retry':False,'full46_accepted':False,'full_A_K_complete':False})
    assert result.returncode == 0, 'Preserve failed postcheck; no automatic retry'
    print(json.dumps({'original0077_source_and_frozen_postconditions_passed':True,
                      'proof':str(OUTPUT),'proof_sha256':sha(OUTPUT),
                      'full46_accepted':False,'full_A_K_complete':False}),flush=True)


if __name__ == '__main__':
    main()
