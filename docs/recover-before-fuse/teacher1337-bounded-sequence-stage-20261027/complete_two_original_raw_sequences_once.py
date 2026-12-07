"""Observe the two already started first attempts, collect each once, then exit.

No scientific entry, source retry, task submission, restart or timer is created.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

P = Path(__file__).resolve().parent
OUT = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-original-raw-two-sequence-readback-20261028T0150')
FRAMEWORK = P / 'original_raw_teacher_first_attempts.py'
QUERY = r'''
from pathlib import Path
import json,subprocess,sys,time
p=json.load(sys.stdin);result={}
for sid,c in p.items():
 root=Path(c['root']);f=root/'numeric-supervisor-terminal.json'
 r=subprocess.run(['docker','inspect',c['container']],capture_output=True,text=True)
 state=json.loads(r.stdout)[0]['State'] if r.returncode==0 else None
 result[sid]={'terminal_available':f.exists(),'terminal':json.loads(f.read_text()) if f.exists() else None,'actual_container_state':state,'observation_time':time.time()}
print(json.dumps(result))
'''


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def main():
    digest = hashlib.sha256(FRAMEWORK.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location('read_only_original_raw_controller', FRAMEWORK)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cases = {sid:m.config(sid) for sid in ('0078','0087')}
    for sid,c in cases.items():
        name = 'reserved-prestart-launch-continuation-observed.json' if sid == '0087' else 'first-original-raw-numeric-launch-observed.json'
        receipt = json.loads((c['local']/name).read_bytes())
        assert receipt['SSH_observed_exit_code'] == 0 and receipt['first_numeric_attempt_started'] is True
        assert receipt['container_name'] == c['container']
    assert not OUT.exists()
    claim = P / 'two-original-raw-numerical-readback-once.json'
    save(claim, {'at':m.now(),'PID':os.getpid(),'framework_sha256':digest,'output':str(OUT),
                 'new_task_submitted':False,'numerical_retry':False})
    OUT.mkdir()
    pending = set(cases)
    result = {}
    payload = {sid:{k:c[k] for k in ('root','container')} for sid,c in cases.items()}
    while pending:
        assert hashlib.sha256(FRAMEWORK.read_bytes()).hexdigest() == digest
        try:
            observed = m.ssh_json(QUERY, {sid:payload[sid] for sid in pending})
        except Exception as error:
            print(json.dumps({'at':m.now(),'phase':'read_only_observation_unavailable',
                              'error_type':type(error).__name__,'no_task_restarted':True}), flush=True)
            time.sleep(60)
            continue
        for sid in sorted(pending):
            row = observed[sid]
            if not row['terminal_available']:
                print(json.dumps({'at':m.now(),'sequence':sid,'phase':'waiting_same_first_numeric_attempt',
                                  'container_state':row['actual_container_state'],
                                  'source_or_numeric_retry':False}), flush=True)
                continue
            destination = OUT / ('sequence'+sid)
            with (OUT / ('collection-'+sid+'.log')).open('x') as log:
                r = subprocess.run([sys.executable,'-u',str(FRAMEWORK),'collect','--sequence',sid,
                                    '--output',str(destination)], stdout=log,stderr=subprocess.STDOUT)
            record = {'at':m.now(),'observed_collector_exit_code':r.returncode,
                      'output':str(destination),'automatic_retry':False}
            save(OUT / ('collection-'+sid+'-observed-exit.json'), record)
            final = destination / f'sequence{sid}-original-six-oracle-terminal-readback.json'
            if r.returncode == 0:
                data = json.loads(final.read_bytes())
                assert data['original_six_numeric_oracles_passed'] is True
                record.update(accepted_scoped_sequence=True, final_receipt=str(final),
                              final_receipt_sha256=hashlib.sha256(final.read_bytes()).hexdigest())
            else:
                record.update(accepted_scoped_sequence=False, failure_preserved=True)
            result[sid] = record
            print(json.dumps({'sequence':sid,**record}), flush=True)
        pending -= set(result)
        if pending:
            time.sleep(60)
    save(OUT / 'two-first-sequence-readbacks-terminal.json', {
        'at':m.now(),'sequences':result,'all_two_scoped_sequences_accepted':all(r['accepted_scoped_sequence'] for r in result.values()),
        'full46_accepted':False,'full_A_K_complete':False,'teacher3407_modified':False,
        'source_deleted':False,'automatic_retry':False})
    raise SystemExit(0 if all(r['accepted_scoped_sequence'] for r in result.values()) else 1)


if __name__ == '__main__':
    main()
