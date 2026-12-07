"""Unactivated0025 source7 stream; specific grant and successful numeric exit required."""
from pathlib import Path
import argparse
import base64
import datetime
import importlib.util
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
PREP = HERE / 'teacher1337-unused-collector-identity-repair-20261031/sequence0025/source_preparation.json'
PREP_SHA = 'c41d5c2453ed7f4250484b9a51e91d36da9644d959e524800b3bd980e7e0ccee'
HELPER_SHA = '93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'
ATTEMPT = HERE / '0025-original7-remote-stream-SHA-first-once'
HOST = 'lbin@10.100.35.112'


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def validate_grant(grant, files):
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == '0025_original7_Mac_to112_stream_SHA_once'
    assert grant['destination'] == HOST and grant['files'] == files and len(files) == 7
    assert type(grant['execution_count']) is int and grant['execution_count'] == 1
    assert grant['automatic_retry'] is False
    assert grant['source_data_transfer_authorized'] is True and grant['no_remote_payload_storage'] is True
    assert grant['remote_helper_SHA256'] == HELPER_SHA


def ssh(code, stream):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST,
                           'python3 -c ' + shlex.quote(code)], stdin=stream,
                          capture_output=True, text=True)


CHECK = r'''
import sys,json,base64,hashlib,subprocess
from pathlib import Path
p=json.load(sys.stdin)
raw=base64.b64decode(p['prep_bytes'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='c41d5c2453ed7f4250484b9a51e91d36da9644d959e524800b3bd980e7e0ccee'
assert (Path('/home/lbin/rbf-original1337-first0025-cache-numeric-20261030')/'source_preparation.json').read_bytes()==raw
helper=base64.b64decode(p['helper_bytes'],validate=True)
assert hashlib.sha256(helper).hexdigest()=='93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'
old=p['original_inventory'];cid=old['container_identity']['Id'];state=old['state']
x=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert x['Id']==cid and x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert x['Name']=='/rbf-original1337-first0025-cache-numeric-20261030-numeric'
assert '/job/run_first0025_complete_cache_candidate.py' in x['Args'] and x.get('RestartCount',0)==0
assert x['State']==state
assert state['Status']=='exited' and state['Running'] is False and state['ExitCode']==0 and state['OOMKilled'] is False
assert old['contract_sha256']=='bb611d9ab94746271b002ddfda15753c18d3fbb6d900a0ac66971255a2fe7eeb'
assert old['stage_manifest_sha256']=='d1aa9cd3c73f335d5ad41550deac9aa3363c8b4c02c7e282a702057d4a7d65ba'
print(json.dumps({'state':state,'CID':cid,'source_preparation_SHA_passed':True,'helper_SHA_passed':True}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--authorization', type=Path, required=True)
    ap.add_argument('--terminal-readback', type=Path, required=True)
    args = ap.parse_args()
    prep_raw = PREP.read_bytes()
    prep = json.loads(prep_raw)
    files = prep['original_files']
    assert prep['sequence'] == '0025' and prep['seed'] == 1337 and len(files) == 7
    grant_raw = args.authorization.read_bytes()
    validate_grant(json.loads(grant_raw), files)
    readback = args.terminal_readback.absolute()
    assert readback.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not (readback / 'collection-failure.json').exists()
    proof = json.loads((readback / 'terminal-outputs-complete-source-seven-pending.json').read_bytes())
    assert proof['sequence'] == '0025' and proof['all_saved_small_outputs_remote_SHA_passed'] is True
    assert proof['all_manifest_members_and_original_gzip_remote_SHA_passed'] is True
    saved = json.loads((readback / 'saved-small-files-remote-SHA.json').read_bytes())
    assert saved['saved_small_files_streamed_back_to112_SHA_passed'] is True
    inventory = json.loads((readback / 'remote-inventory-and-payload.json').read_bytes())
    before = {}
    for item in files:
        path = Path(item['path'])
        assert path.is_relative_to('/Volumes/Data/test/recover-before-fuse')
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert path.is_file() and path.stat().st_size == item['bytes']
        before[str(path)] = identity(path)
    helper_raw = (HERE / 'remote_stdin_sha_readonly.py').read_bytes()
    spec = importlib.util.spec_from_file_location('transport_only0025', HERE / 'collect0025_outputs_via112_once.py')
    bridge = importlib.util.module_from_spec(spec); spec.loader.exec_module(bridge)
    checked = bridge.call(CHECK, dict(prep_bytes=base64.b64encode(prep_raw).decode(),
                                     helper_bytes=base64.b64encode(helper_raw).decode(), original_inventory=inventory))
    ATTEMPT.mkdir(exist_ok=False)

    def save(name, value):
        with (ATTEMPT / name).open('x') as stream:
            json.dump(value, stream, indent=2); stream.write('\n')

    save('actual-start.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
         source_identities=before, source_files=files, terminal_readback=str(readback),
         successful_original_container=checked, Mac_numeric_or_SHA_work=False))
    (ATTEMPT / 'authorization.json').write_bytes(grant_raw)
    try:
        records = []
        for index,item in enumerate(files):
            path = Path(item['path'])
            assert identity(path) == before[str(path)]
            argv = ['remote_stdin_sha_readonly.py','--expected-bytes',str(item['bytes']),
                    '--expected-sha256',item['sha256']]
            code = ('import hashlib,sys; s='+repr(helper_raw.decode())+
                    '; assert hashlib.sha256(s.encode()).hexdigest()=='+repr(HELPER_SHA)+
                    '; sys.argv='+repr(argv)+'; exec(compile(s,sys.argv[0],"exec"))')
            with path.open('rb') as source:
                result = ssh(code, source)
            save('stream-'+str(index)+'-exit.json',dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr))
            assert result.returncode == 0, 'Retain failure; never retry automatically'
            value = json.loads(result.stdout)
            assert value['bytes'] == item['bytes'] and value['sha256'] == item['sha256']
            assert value['exact_EOF'] is True and value['source_payload_stored'] is False
            assert value['model_or_oracle_executed'] is False
            assert identity(path) == before[str(path)]
            records.append(dict(source=item,remote_readback=value))
        for path,old in before.items():
            assert identity(Path(path)) == old
        save('complete-original7-remote-stream-SHA.json',dict(records=records,
             all7_full_source_SHA_passed_on112=True,Mac_source_SHA_computation=False,
             remote_payload_stored=False,source_deleted=False,final_source_target_factor_join_still_required=True,
             full46_accepted=False,automatic_retry=False))
    except BaseException as exc:
        save('failure.json',dict(error=str(exc),automatic_retry=False));raise


if __name__ == '__main__':
    main()
