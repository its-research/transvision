"""Bounded handoff: preserve all existing jobs, launch at most one source rank.

Uses the exact approved read_batch_once.py without modifying it. No automatic
retry, polling loop, task restart, numerical execution, or source-data deletion.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import json
import subprocess
import sys
import read_batch_once as source

P = Path(__file__).resolve().parent
ORDER = (5,3,7,4,2)
AUTH = P/'direct-human-five-batch-source-read-once-authorization.json'
AUTH_SHA = 'd74011bae5a55c17cec71b1536bec6fff30402e473b3f58ed389427b86f93adf'
ENTRY_SHA = '7019c4f9bd9ddb6a7bb0d1b14762777d1005f8e8dbacfc44f5fe3dc8e9c591fc'
CONTAINER = 'rbf-original1337-first0037-cache-numeric-20261028-numeric'
CONTAINER_ID = 'e9d08310bf4e7181de2dd56d952092d03df5e34eb84ce107854e2d15efe8bbd5'


def select_next(states):
    """Every attempted but not qualified rank blocks every subsequent rank."""
    if any(v=='failed' for v in states.values()):return {'held':'source_failure_preserved'}
    if any(v=='attempted_unfinished' for v in states.values()):return {'held':'inspect_same_attempt_do_not_restart'}
    for rank in ORDER:
        if states[rank]=='not_started':return {'next_rank':rank}
    return {'all_five_source_batches_complete':True,'numeric_execution':False}


def completed_receipt(path,c):
    r=json.loads(path.read_bytes())
    assert r['contract']==c and r['actual_SSH_exit_code']==0
    assert r['registered_identity_before_and_after_passed'] is True
    assert r['numeric_execution'] is False and r['teacher_target_accepted'] is False
    result=r['result'];proof=result['whole_archive_proof']
    assert result['all_selected_original_member_SHA_reread'] is True
    assert proof['complete_archive_sha256']==c['registered_archive_sha256']
    assert proof['complete_archive_bytes']==c['registered_archive_bytes']
    assert proof['all_original_file_members_SHA_passed']==c['all_original_file_members_to_verify']
    assert proof['all_original_directory_members_checked']==c['all_original_directory_members_to_verify']
    assert result['payload_bytes']==c['selected_original_bytes']
    assert len(result['files'])==c['selected_member_count']
    assert {f['archive_member'] for f in result['files']}==set(c['selected_members'])
    for f in result['files']:
        pin=c['selected_members'][f['archive_member']]
        assert f['sha256']==pin['sha256'] and f['bytes']==pin['bytes']
        expected=path.parent/'original'/Path(f['archive_member']).parts[1]/Path(f['archive_member']).name
        assert Path(f['path'])==expected and expected.stat().st_size==f['bytes']
        assert not any(q.is_symlink() for q in (expected,*expected.parents))
    return {'path':str(path),'sha256':source.sha(path)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--advance',action='store_true');a=ap.parse_args()
    assert source.sha(P/'read_batch_once.py')==ENTRY_SHA
    contracts={}
    for rank in ORDER:
        c,_,_=source.bindings(rank);contracts[rank]=c
        source.authorization(AUTH,AUTH_SHA,rank,c)
    with (P/'advance-controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        states={};proofs=[]
        for rank in ORDER:
            out=source.BASE/('teacher1337-remaining23-rank%d-source-once-20261028'%rank)
            receipt=out/'complete-source-readback.json'
            if (out/'failure-preserved.json').exists():states[rank]='failed'
            elif receipt.exists():
                proofs.append(completed_receipt(receipt,contracts[rank]));states[rank]='complete'
            elif (P/('rank%d-attempt-consumed.json'%rank)).exists() or out.exists():states[rank]='attempted_unfinished'
            else:states[rank]='not_started'
        decision=select_next(states)
        observed={'at':datetime.datetime.now().astimezone().isoformat(),'source_states':states,
                  'prior_complete_receipts':proofs,'decision':decision,'source_transfer_started':False}
        if 'next_rank' in decision:
            # Failure of observation is not a terminal state and never permits dispatch.
            r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                'lbin@10.100.35.112','docker inspect '+CONTAINER],capture_output=True,text=True)
            assert r.returncode==0,'0037 observation unavailable; preserve and wait'
            container=json.loads(r.stdout)[0];assert container['Id']==CONTAINER_ID
            state=container['State'];observed['0037_state']=state
            if state['Running'] or state['Status']!='exited':
                observed['decision']={'held':'0037_not_terminal'}
            elif state['ExitCode']!=0:
                observed['decision']={'held':'0037_failure_requires_review_no_restart'}
            elif not a.advance:
                observed['decision']={'next_rank':decision['next_rank'],'held':'check_only'}
            else:
                stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
                note=P/('advance-observation-'+stamp+'.json')
                source.save(note,observed)
                # The approved entry repeats fresh resource and registration checks.
                child=subprocess.Popen([sys.executable,str(P/'read_batch_once.py'),'--rank',str(decision['next_rank']),
                    '--authorization',str(AUTH),'--authorization-sha256',AUTH_SHA])
                source.save(P/('advance-launch-'+stamp+'.json'),{'at':observed['at'],'rank':decision['next_rank'],
                    'child_pid':child.pid,'approved_entry_sha256':ENTRY_SHA,'authorization_sha256':AUTH_SHA})
                code=child.wait()
                source.save(P/('advance-exit-'+stamp+'.json'),{'actual_child_exit_code':code,'automatic_retry':False})
                raise SystemExit(code)
        stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
        source.save(P/('advance-observation-'+stamp+'.json'),observed)
        print(json.dumps(observed))


if __name__=='__main__':main()
