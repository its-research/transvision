"""Prepared 112-only source SHA stream. Explicit new transfer grant required."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,subprocess,sys

ROOT=Path('/home/lbin/rbf-approved0033-terminal-collection-preparation-20261104')
NAME='rbf-original1337-first0033-cache-numeric-20261030-numeric'
HOST='lbin@10.100.35.112'

def validate_grant(g,files,source_sha,helper_sha):
    assert g['approved'] is True and g['direct_human_reply_received'] is True
    assert g['scope']=='0033_original7_Mac_to112_stream_SHA_once'
    assert g['destination']==HOST and g['files']==files and len(files)==7
    assert g['source_preparation_SHA']==source_sha and g['remote_helper_SHA256']==helper_sha
    assert type(g['execution_count']) is int and g['execution_count']==1
    assert g['automatic_retry'] is False and g['no_remote_payload_storage'] is True
    assert g['source_data_transfer_authorized'] is True and g['human_approval_text'].strip()

def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    parser=argparse.ArgumentParser();parser.add_argument('--authorization',type=Path,required=True)
    args=parser.parse_args();raw=(ROOT/'source_preparation.json').read_bytes()
    source_sha=hashlib.sha256(raw).hexdigest();source=json.loads(raw);files=source['original_files']
    assert source['seed']==1337 and source['sequence']=='0033'
    assert len(files)==7 and sum(x['bytes'] for x in files)==10381284865
    grant=json.loads(args.authorization.read_bytes())
    validate_grant(grant,files,source_sha,hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    state=json.loads(subprocess.check_output(['docker','inspect',NAME],text=True))[0]
    assert state['State']['Status']=='exited' and state['State']['ExitCode']==0
    assert not state['State']['Running'] and not state['State']['OOMKilled'] and state.get('RestartCount',0)==0
    assert state['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
    assert '/job/run_first0033_complete_cache_candidate.py' in state['Args']
    out=ROOT/'original7-stream-once';out.mkdir(exist_ok=False)
    started=datetime.datetime.now().astimezone().isoformat();records=[]
    try:
        for item in files:
            h=hashlib.sha256();remaining=item['bytes']
            while remaining:
                block=sys.stdin.buffer.read(min(4*1024**2,remaining))
                assert block,'truncated original source stream'
                remaining-=len(block);h.update(block)
            assert h.hexdigest()==item['sha256'],'original source SHA mismatch'
            records.append({k:item[k] for k in ('path','bytes','sha256')})
            (out/'progress.json').write_text(json.dumps(dict(completed_files=len(records),total_files=7))+'\n')
        assert sys.stdin.buffer.read(1)==b'','extra source stream bytes'
        report=dict(started_at=started,finished_at=datetime.datetime.now().astimezone().isoformat(),
                    sequence='0033',all7_full_source_SHA_passed_on112=True,files=records,
                    source_preparation_SHA=source_sha,successful_numeric_container_id=state['Id'],
                    remote_payload_saved=False,Mac_computation=False,numeric_or_model_rerun=False,
                    authorization_SHA=hashlib.sha256(args.authorization.read_bytes()).hexdigest())
        (out/'complete-source-seven.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
    except BaseException as e:
        (out/'failure.json').write_text(json.dumps(dict(error_type=type(e).__name__,error=str(e),automatic_retry=False))+'\n')
        raise

if __name__=='__main__':main()
