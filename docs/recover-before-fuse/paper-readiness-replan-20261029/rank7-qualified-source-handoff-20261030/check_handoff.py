"""Read-only first-rank4/2 handoff; never dispatch or retry a source transfer."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import sys

HERE=Path(__file__).resolve().parent
P=HERE.parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
OLD=P.parent/'teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916'
RETRY=P/'interruption-resolution-20261029T2046/rank7/retry-preparation'
OUTPUT=BASE/'teacher1337-remaining23-rank7-source-observed-retry-once-20261029'

def ref(path):
    data=Path(path).read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

def observed_archive_bytes(value, expected):
    """Validate partial telemetry; final archive proof remains in the receipt."""
    observed=value['archive_bytes_latest_observed']
    if isinstance(observed,dict):
        assert set(observed)=={'bytes','field','observed_at','final_complete_SHA'}
        assert observed['field']=='compressed_bytes'
        assert observed['final_complete_SHA'] is False
        assert isinstance(observed['observed_at'],(int,float))
        observed=observed['bytes']
    assert type(observed) is int and 0<=observed<=expected
    return observed

def verified_retry(old,contract,terminal_observation):
    grant=RETRY/'human-authorization.json'
    assert ref(grant)['sha256']=='1ced9c9f3db361023ba2ddb300cb9ef1ccff0636849c50e9406bc0e02bb59cd0'
    auth=json.loads(grant.read_bytes())
    assert auth['human_approved'] and auth['direct_human_reply_received']
    assert auth['scope']=='rank7_original_source_terminal_observed_retry_once'
    assert auth['entry_sha256']==ref(RETRY/'read_rank7_observed_retry_once.py')['sha256']
    assert auth['registered_archive_sha256']==contract['registered_archive_sha256']
    assert auth['registered_archive_bytes']==contract['registered_archive_bytes']
    assert set(auth['ranks'])=={'7'} and auth['maximum_attempts_per_rank']==1
    if (OUTPUT/'failure-preserved.json').exists():
        return None, 'new_rank7_failure_preserved_no_automatic_retry'
    receipt=OUTPUT/'complete-source-readback.json'
    if not receipt.exists():
        return None, 'await_authorized_rank7_complete_source_readback'
    if terminal_observation is None:
        return None, 'read_remote_terminal_before_handoff'
    observation=json.loads(terminal_observation.read_bytes())
    terminal=observation['remote_terminal_full_SHA_readback']
    assert terminal['exists'] and terminal['value'] is not None
    value=terminal['value']
    assert value['exit_code']==0 and value['full_archive_SHA_passed']
    assert value['primary_failure'] is None and value['output_encoder_finished']
    observed_archive_bytes(value,contract['registered_archive_bytes'])
    assert json.loads((OUTPUT/'actual-exit.json').read_bytes())['actual_SSH_exit_code']==0
    # Original validator checks all archive bytes/SHA, all selected35 file
    # identities, paths/sizes and before/after registered artifact identity.
    receipt_ref=old.completed_receipt(receipt,contract)
    return dict(receipt=receipt_ref,authorization=ref(grant),remote_terminal_observation=ref(terminal_observation)),None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--terminal-observation',type=Path);args=ap.parse_args()
    pin=json.loads((HERE/'original-controller-pin.json').read_bytes())
    assert ref(pin['path'])['sha256']==pin['sha256']
    sys.path.insert(0,str(OLD))
    spec=importlib.util.spec_from_file_location('original_source_advance',pin['path'])
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    source=old.source
    assert ref(OLD/'read_batch_once.py')['sha256']==old.ENTRY_SHA
    states={};receipts=[];contracts={}
    for rank in old.ORDER:
        contract,_,_=source.bindings(rank);contracts[rank]=contract
        source.authorization(old.AUTH,old.AUTH_SHA,rank,contract)
        out=BASE/('teacher1337-remaining23-rank%d-source-once-20261028'%rank)
        receipt=out/'complete-source-readback.json'
        if (out/'failure-preserved.json').exists():states[rank]='failed'
        elif receipt.exists():
            receipts.append(old.completed_receipt(receipt,contract));states[rank]='complete'
        elif (OLD/('rank%d-attempt-consumed.json'%rank)).exists() or out.exists():states[rank]='attempted_unfinished'
        else:states[rank]='not_started'
    history=dict(states)
    replacement,hold=verified_retry(old,contracts[7],args.terminal_observation)
    if replacement:
        assert states[7] in ('failed','attempted_unfinished','complete')
        states[7]='complete'
    decision={'held':hold} if hold else old.select_next(states)
    report=dict(at=datetime.datetime.now().astimezone().isoformat(),historical_original_states=history,
        source_states_after_qualified_retry_only=states,prior_original_receipts=receipts,
        qualified_rank7_replacement=replacement,decision=decision,original_failures_deleted=False,
        source_transfer_started=False,remote_operations=False,numeric_execution=False,
        original_grant_entry_and_contracts_unchanged=True,
        next_execution_still_requires0037_terminal_and_fresh112_Mac_resource_registration_admission=True)
    path=HERE/('handoff-check-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')+'.json')
    with path.open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(dict(report=ref(path),decision=decision,states=states)))

if __name__=='__main__':main()
