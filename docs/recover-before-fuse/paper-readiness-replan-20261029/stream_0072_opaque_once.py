"""Mac byte transport only. Original validation/launch code executes on112.

No SHA, AST, compilation, numeric code, compression or environment changes.
"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

REMOTE='/home/lbin/rbf-approved0072-opaque-controller-preparation-20261104'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','Compression=no','lbin@10.100.35.112']
HERE=Path(__file__).absolute().parent
SOURCE=HERE/'teacher1337-unused-own-decoded-resource-admission-20261030/sequence0072'


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source-readback','stage']);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir()
    manifest=json.loads((SOURCE/'candidate-stage-manifest.json').read_bytes())
    assert manifest['sequence']=='0072' and len(manifest['files'])==19
    # Byte identity validation is exclusively server-side, against the pinned
    # original manifest. This process performs ordinary metadata and transport.
    for row in manifest['files']:
        path=Path(row['source'])
        assert path.is_file() and not any(x.is_symlink() for x in (path,*path.parents))
        assert path.stat().st_size==row['bytes']
    header=subprocess.run(SSH+['cat '+REMOTE+'/stage-wire.json'],capture_output=True,check=True).stdout
    command=(REMOTE+'/validate_incoming_source_bytes_once.py' if a.mode=='source-readback'
             else REMOTE+'/execute_pinned_original_REMOTE.py')
    marker=a.output/'transport-started.json'
    marker.write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),mode=a.mode,
                    automatic_retry=False,Mac_SHA_or_numeric_computation=False))+'\n')
    with (a.output/'stdout.log').open('xb') as stdout,(a.output/'stderr.log').open('xb') as stderr:
        proc=subprocess.Popen(SSH+['python3 -B '+command],stdin=subprocess.PIPE,stdout=stdout,stderr=stderr)
        error=None
        try:
            proc.stdin.write(header)
            for row in manifest['files']:
                with Path(row['source']).open('rb') as f:
                    for block in iter(lambda:f.read(4*1024**2),b''):
                        proc.stdin.write(block)
            proc.stdin.close();code=proc.wait()
        except BaseException as exc:
            error=type(exc).__name__
            try:proc.stdin.close()
            except OSError:pass
            code=proc.wait()
    result=dict(at=datetime.datetime.now().astimezone().isoformat(),mode=a.mode,SSH_exit_code=code,
                error_type=error,automatic_retry=False,Mac_SHA_or_numeric_computation=False)
    (a.output/'transport-finished.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    assert code==0 and error is None,'preserve same failed transport; no automatic retry'


if __name__=='__main__':
    main()
