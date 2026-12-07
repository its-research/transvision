"""Explicit source-transfer grant required. Mac forwards file descriptors only."""
from pathlib import Path
import argparse
import datetime
import json
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE / 'teacher1337-unused-own-decoded-resource-admission-20261030/sequence0016/source_preparation.json'
ATTEMPT = HERE / '0016-original7-remote-stream-SHA-first-once'
CID = '961b003474345964da4538b66b2451ace9db4e32b5edbc3fa240c6637507bb83'
HOST = 'lbin@10.100.35.112'


def identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def validate_grant(grant, files):
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == '0016_original7_Mac_to112_stream_SHA_once'
    assert grant['destination'] == HOST and grant['files'] == files
    assert grant['execution_count'] == 1 and grant['automatic_retry'] is False
    assert grant['source_data_transfer_authorized'] is True
    assert grant['no_remote_payload_storage'] is True
    assert len(grant['remote_helper_SHA256']) == 64


def ssh(code, stream=None):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST,
                           'python3 -c ' + shlex.quote(code)], stdin=stream,
                          capture_output=True, text=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--authorization', type=Path, required=True)
    args = ap.parse_args()
    prep = json.loads(PREP.read_bytes())
    files = prep['original_files']
    assert prep['sequence'] == '0016' and prep['seed'] == 1337 and len(files) == 7
    grant = json.loads(args.authorization.read_bytes())
    validate_grant(grant, files)
    before = {}
    for spec in files:
        path = Path(spec['path'])
        assert path.is_relative_to('/Volumes/Data/test/recover-before-fuse')
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert path.is_file() and path.stat().st_size == spec['bytes']
        before[str(path)] = identity(path)
    # Preserve the original active task; begin streaming only after successful exit.
    check = ssh("import subprocess,json; x=json.loads(subprocess.check_output(['docker','inspect',"
                + repr(CID) + "],text=True))[0]; assert x['Id']==" + repr(CID)
                + "; assert x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';"
                + "s=x['State']; assert s['Status']=='exited' and s['ExitCode']==0; print(json.dumps(s))")
    assert check.returncode == 0, 'Wait for original successful exit; do not stream or restart'
    helper = (HERE / 'remote_stdin_sha_readonly.py').read_text()
    ATTEMPT.mkdir(exist_ok=False)
    def save(name, value):
        with (ATTEMPT / name).open('x') as out:
            json.dump(value, out, indent=2)
            out.write('\n')
    save('actual-start.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
                                 source_identities=before, source_files=files,
                                 successful_original_container=json.loads(check.stdout)))
    try:
        results = []
        for index, spec in enumerate(files):
            path = Path(spec['path'])
            assert identity(path) == before[str(path)]
            argv = ['remote_stdin_sha_readonly.py', '--expected-bytes', str(spec['bytes']),
                    '--expected-sha256', spec['sha256']]
            code = ('import hashlib,sys; s=' + repr(helper)
                    + '; assert hashlib.sha256(s.encode()).hexdigest()==' + repr(grant['remote_helper_SHA256'])
                    + '; sys.argv=' + repr(argv) + '; exec(compile(s,sys.argv[0],"exec"))')
            with path.open('rb') as source:
                result = ssh(code, source)
            save('stream-' + str(index) + '-exit.json', dict(exit_code=result.returncode,
                                                          stdout=result.stdout, stderr=result.stderr))
            assert result.returncode == 0, 'Failure retained; no automatic retry'
            value = json.loads(result.stdout)
            assert value['bytes'] == spec['bytes'] and value['sha256'] == spec['sha256']
            assert identity(path) == before[str(path)]
            results.append(dict(source=spec, remote_readback=value))
        for path, original in before.items():
            assert identity(Path(path)) == original
        save('complete-original7-remote-stream-SHA.json', dict(
            at=datetime.datetime.now().astimezone().isoformat(), records=results,
            all7_full_source_SHA_passed_on112=True, Mac_source_SHA_computation=False,
            remote_payload_stored=False, source_deleted=False,
            original_six_oracles_and_final_collector_still_required=True,
            full46_accepted=False, automatic_retry=False))
    except BaseException as error:
        save('failure.json', dict(error=str(error), automatic_retry=False))
        raise
