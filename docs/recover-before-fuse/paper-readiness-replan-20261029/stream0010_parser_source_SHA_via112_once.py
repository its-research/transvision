"""Unactivated0010 source7 stream; specific grant and successful numeric exit required."""
from pathlib import Path
import argparse
import base64
import datetime
import importlib.util
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
PREP = HERE / '0010-original7-remote-stream-source-preparation-20261101.json'
PREP_SHA = '8563160ae7111d8cee91b89c68a9beb5cf8fd8275d0e2413482fa3b5e22a062f'
HELPER_SHA = '93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'
ATTEMPT = HERE / '0010-original7-remote-stream-SHA-first-once'
HOST = 'lbin@10.100.35.112'


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def validate_grant(grant, files):
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == '0010_original7_Mac_to112_stream_SHA_once'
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
assert hashlib.sha256(raw).hexdigest()=='8563160ae7111d8cee91b89c68a9beb5cf8fd8275d0e2413482fa3b5e22a062f'
root=Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
contract_raw=(root/'sequence0010-payload-cache-retry-contract.json').read_bytes()
assert hashlib.sha256(contract_raw).hexdigest()=='a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469'
contract=json.loads(contract_raw)
source_pin=contract['metadata']['current_source_readback']
registered_raw=(root/source_pin['name']).read_bytes()
assert hashlib.sha256(registered_raw).hexdigest()==source_pin['sha256']=='655e905f80ff6f2d6c431f895637542d6f703c5c5d712d7f32095f3ba53b6c68'
registered=json.loads(registered_raw);prepared=json.loads(raw)
expected={x['name']:(x['bytes'],x['sha256']) for x in registered['members']}
actual={x['archive_member']:(x['bytes'],x['sha256']) for x in prepared['original_files']}
assert actual==expected and len(actual)==len(prepared['original_files'])==7
assert sum(x['bytes'] for x in prepared['original_files'])==prepared['total_bytes']==8027768999
import shutil
mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
resources={'MemAvailable':mem['MemAvailable'],'free_bytes':shutil.disk_usage(root).free,'new_resource_caps':False}
assert resources['MemAvailable']>0 and resources['free_bytes']>0
helper=base64.b64decode(p['helper_bytes'],validate=True)
assert hashlib.sha256(helper).hexdigest()=='93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'
old=p['original_inventory'];cid=old['container_identity']['Id'];state=old['state']
x=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert x['Id']==cid and x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert x['Name']=='/rbf-original1337-retry0010-jumps-once-20261029-numeric'
assert '/job/run_sequence0010_payload_cache_retry.py' in x['Args'] and x.get('RestartCount',0)==0
assert x['State']==state
assert state['Status']=='exited' and state['Running'] is False and state['ExitCode']==0 and state['OOMKilled'] is False
assert old['contract_sha256']=='a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469'
assert old['stage_manifest_sha256']=='49f39b5609ffea3cf248987f5b4e39bb30b598789395c763a27a7f7b7a5893a1'
print(json.dumps({'state':state,'CID':cid,'source_preparation_SHA_passed':True,'helper_SHA_passed':True,'fresh_resources':resources}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--authorization', type=Path, required=True)
    ap.add_argument('--terminal-readback', type=Path, required=True)
    args = ap.parse_args()
    # Serialize raw-source streams; this is not a numerical-job dependency.
    prior = json.loads((HERE/'0016-original7-remote-stream-SHA-first-once/complete-original7-remote-stream-SHA.json').read_bytes())
    assert prior['all7_full_source_SHA_passed_on112'] is True
    assert not (HERE/'0016-original7-remote-stream-SHA-first-once/failure.json').exists()
    prep_raw = PREP.read_bytes()
    prep = json.loads(prep_raw)
    files = prep['original_files']
    assert prep['sequence'] == '0010' and prep['seed'] == 1337 and len(files) == 7
    grant_raw = args.authorization.read_bytes()
    validate_grant(json.loads(grant_raw), files)
    readback = args.terminal_readback.absolute()
    assert readback.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not (readback / 'collection-failure.json').exists()
    proof = json.loads((readback / 'terminal-outputs-complete-source-seven-pending.json').read_bytes())
    assert proof['sequence'] == '0010' and proof['all_saved_small_outputs_remote_SHA_passed'] is True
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
    spec = importlib.util.spec_from_file_location('transport_only0010', HERE / 'collect0010_parser_outputs_via112_once.py')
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
