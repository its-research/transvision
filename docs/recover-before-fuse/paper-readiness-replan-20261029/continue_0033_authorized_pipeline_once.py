"""Single foreground transport/preflight/launch chain; Mac orchestration only."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).absolute().parent
ROOT=HERE/'0033-approved-after-dedup-20261104'
REMOTE='/home/lbin/rbf-approved0033-opaque-controller-20261104'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112']


def main():
    output=ROOT/'pipeline-once';output.mkdir()
    record=dict(started=datetime.datetime.now().astimezone().isoformat(),stage='waiting_for_existing_source_transport',
                automatic_retry=False,Mac_SHA_or_numeric_computation=False)
    def save():
        (output/'pipeline.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
    save()
    try:
        finished=ROOT/'source-readback/transport-finished.json'
        # Wait on this specific live transport, not a recurring experiment poll.
        deadline=time.monotonic()+3600
        while not finished.exists():
            assert time.monotonic()<deadline,'transport completion unobserved; do not restart'
            time.sleep(10)
        source=json.loads(finished.read_bytes())
        assert source['SSH_exit_code']==0 and source['error_type'] is None
        proof=subprocess.run(SSH+['cat '+REMOTE+'/source-readback-proof.json'],capture_output=True,check=True)
        assert json.loads(proof.stdout)['passed'] is True
        with (output/'source-readback-proof.json').open('xb') as f:f.write(proof.stdout)
        record.update(stage='stage_requested');save()
        stage=subprocess.run([sys.executable,str(HERE/'stream_0033_opaque_once.py'),'stage',
                              '--output',str(ROOT/'stage-transport')],capture_output=True,text=True)
        (output/'stage-client.stdout').write_text(stage.stdout)
        (output/'stage-client.stderr').write_text(stage.stderr)
        assert stage.returncode==0,'preserve same stage attempt without retry'
        for mode in ('preflight','numeric'):
            record.update(stage=mode+'_requested');save()
            cmd='python3 -B '+REMOTE+'/execute_pinned_original_REMOTE.py < '+REMOTE+'/'+mode+'-wire.json'
            with (output/(mode+'.stdout')).open('xb') as stdout,(output/(mode+'.stderr')).open('xb') as stderr:
                run=subprocess.run(SSH+[cmd],stdout=stdout,stderr=stderr)
            record[mode+'_SSH_exit_code']=run.returncode
            assert run.returncode==0,'preserve same '+mode+' attempt without retry'
        record.update(stage='numeric_launched_once',finished=datetime.datetime.now().astimezone().isoformat());save()
    except BaseException as exc:
        record.update(stage='failed_preserve_same_attempt',error_type=type(exc).__name__,
                      error=str(exc),finished=datetime.datetime.now().astimezone().isoformat());save()
        raise


if __name__=='__main__':
    main()
