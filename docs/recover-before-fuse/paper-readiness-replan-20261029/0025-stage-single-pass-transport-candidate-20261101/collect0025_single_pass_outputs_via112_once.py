"""Transport existing0025 terminal outputs; all SHA/report checks execute on112.

Requires the original numeric-launch result and a separately saved start identity.
Not a source7 collector and never a full sequence acceptance proof.
"""
from pathlib import Path
import argparse
import base64
import datetime
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent.parent
FROZEN_SOURCE = '/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace'
SOURCES = {
    'inventory.py': (HERE / 'collect0025_terminal_inventory_remote.py', 'bcfecfe07dddb1cdc0360d343bfa7de604f109980a2fad2c0c00740f828b0a54'),
    'reader.py': (HERE / 'check0025_terminal_reports_remote.py', '935f9e7fefb0bacdfaf317896cd4eb297daefb4927433f1a4d901343d51d2fff'),
    'postcheck.py': (HERE.parent / 'teacher1337-bounded-sequence-stage-20261027/postcheck_original_rank6_completed.py', '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'),
}

OBSERVE = r'''
import sys,json,subprocess
from pathlib import Path
p=json.load(sys.stdin)
root=Path('/home/lbin/rbf-original1337-first0025-cache-numeric-20261030-transport-repair-20261101')
assert json.loads((root/'numeric-launch.json').read_bytes())==p['launch']
x=json.loads(subprocess.check_output(['docker','inspect',p['cid']],text=True))[0]
assert x['Id']==p['cid'] and x['State']['StartedAt']==p['started']
assert x.get('RestartCount',0)==0, 'Original first attempt must not have restarted'
print(json.dumps({k:x[k] for k in ['Id','Image','Name','Args','State']}))
'''

REMOTE = r'''
from pathlib import Path
import sys,json,base64,hashlib,tempfile,types,subprocess
p=json.load(sys.stdin)
receipt=json.loads(base64.b64decode(p['launch_receipt_bytes'],validate=True))
first=json.loads(base64.b64decode(p['start_observation_bytes'],validate=True))
assert receipt['mode']=='numeric' and receipt['actual_SSH_exit_code']==0 and receipt['automatic_retry'] is False
assert json.loads(receipt['stdout'])==p['launch']
assert first['Id']==p['cid'] and first['State']['StartedAt']==p['started']
pins={'inventory.py':'bcfecfe07dddb1cdc0360d343bfa7de604f109980a2fad2c0c00740f828b0a54','reader.py':'935f9e7fefb0bacdfaf317896cd4eb297daefb4927433f1a4d901343d51d2fff','postcheck.py':'61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'}
assert set(p['sources'])==set(pins)
stage=Path(tempfile.mkdtemp(prefix='rbf0025-terminal-collector-'))
for name,item in p['sources'].items():
 raw=base64.b64decode(item,validate=True);assert hashlib.sha256(raw).hexdigest()==pins[name]
 (stage/name).write_bytes(raw)
m=types.ModuleType('pinned0025_terminal_inventory');exec(compile((stage/'inventory.py').read_bytes(),str(stage/'inventory.py'),'exec'),m.__dict__)
m.ROOT=Path('/home/lbin/rbf-original1337-first0025-cache-numeric-20261030-transport-repair-20261101')
assert json.loads((m.ROOT/'numeric-launch.json').read_bytes())==p['launch']
check=json.loads(subprocess.check_output(['docker','inspect',p['cid']],text=True))[0]
assert check.get('RestartCount',0)==0
result=m.collect(stage/'reader.py',stage/'postcheck.py',Path(p['frozen_source_root']),p['cid'],p['started'])
c=json.loads((m.ROOT/'first0025-complete-cache-candidate-contract.json').read_bytes())
result['archive_expected']={k:c[k] for k in ['task_id','archive_sha256','archive_bytes']}
result['remote_collector_source_stage']=str(stage)
result['input_launch_receipt_SHA256']=hashlib.sha256(base64.b64decode(p['launch_receipt_bytes'],validate=True)).hexdigest()
result['input_start_observation_SHA256']=hashlib.sha256(base64.b64decode(p['start_observation_bytes'],validate=True)).hexdigest()
print(json.dumps(result))
'''

VERIFY_SAVED = r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin)
for name,item in p['files'].items():
 raw=base64.b64decode(item['base64'],validate=True)
 assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
print(json.dumps({'saved_small_files_streamed_back_to112_SHA_passed':True,'files':{n:{k:a[k] for k in ['bytes','sha256']} for n,a in p['files'].items()},'original7_SHA_not_performed':True,'numeric_oracles_reexecuted':False}))
'''


def call(code, payload):
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                        'lbin@10.100.35.112', 'python3 -c ' + shlex.quote(code)],
                       input=json.dumps(payload), text=True, capture_output=True, timeout=240)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def saved_path(root, name):
    rel = Path(name)
    assert not rel.is_absolute() and rel.parts and '..' not in rel.parts
    path = root / rel
    assert not any(p.is_symlink() for p in (path, *path.parents))
    return path


def validated_launch(receipt, observed):
    assert receipt['mode'] == 'numeric' and receipt['actual_SSH_exit_code'] == 0
    assert receipt.get('automatic_retry') is False
    launch = json.loads(receipt['stdout'])
    assert launch['actual_docker_launch_exit_code'] == 0 and launch['automatic_retry'] is False
    assert launch['container_name'] == 'rbf-original1337-first0025-cache-numeric-20261030-transport-repair-20261101-numeric'
    cid = launch['container_ID']
    assert len(cid) == 64 and all(c in '0123456789abcdef' for c in cid)
    assert observed['Id'] == cid
    assert observed['Image'] == 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
    assert observed['Name'] == '/' + launch['container_name']
    assert '/job/run_first0025_complete_cache_candidate.py' in observed['Args']
    assert '/job/run_first0025_complete_cache_candidate.py' in launch['command']
    assert 'bb611d9ab94746271b002ddfda15753c18d3fbb6d900a0ac66971255a2fe7eeb' in launch['command']
    started = observed['State']['StartedAt']
    assert started.endswith('Z') and started != '0001-01-01T00:00:00Z'
    return launch, cid, started


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--numeric-launch-receipt', type=Path, required=True)
    ap.add_argument('--original-start-observation', type=Path, required=True)
    args = ap.parse_args()
    launch_raw = args.numeric_launch_receipt.read_bytes()
    start_raw = args.original_start_observation.read_bytes()
    launch, cid, started = validated_launch(json.loads(launch_raw), json.loads(start_raw))
    out = args.output.absolute()
    assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not any(p.is_symlink() for p in (out, *out.parents)) and not out.exists()
    payload = dict(launch=launch, cid=cid, started=started)
    observed = call(OBSERVE, payload)
    if observed['State']['Running']:
        print(json.dumps(dict(pending_original_container_exit=True, collection_attempt_started=False)))
        return
    out.mkdir(exist_ok=False)
    try:
        (out / 'attempt-start.json').write_text(json.dumps(dict(
            at=datetime.datetime.now().astimezone().isoformat(), CID=cid, StartedAt=started,
            original7_not_opened=True, Mac_numeric_or_SHA_work=False), indent=2) + '\n')
        (out / 'original-numeric-launch-receipt.json').write_bytes(launch_raw)
        (out / 'original-start-observation.json').write_bytes(start_raw)
        payload.update(frozen_source_root=FROZEN_SOURCE,
                       sources={n:base64.b64encode(p.read_bytes()).decode() for n,(p,_) in SOURCES.items()},
                       launch_receipt_bytes=base64.b64encode(launch_raw).decode(),
                       start_observation_bytes=base64.b64encode(start_raw).decode())
        data = call(REMOTE, payload)
        (out / 'remote-inventory-and-payload.json').write_text(json.dumps(data) + '\n')
        for name,item in data['files'].items():
            path = saved_path(out / 'readback', name)
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = base64.b64decode(item['base64'], validate=True)
            assert len(raw) == item['bytes']
            with path.open('xb') as stream:
                stream.write(raw)
        saved = call(VERIFY_SAVED, {'files':{n:dict(bytes=a['bytes'],sha256=a['sha256'],
                     base64=base64.b64encode(saved_path(out/'readback',n).read_bytes()).decode())
                     for n,a in data['files'].items()}})
        (out / 'saved-small-files-remote-SHA.json').write_text(json.dumps(saved, indent=2) + '\n')
        from clearml import Task
        expected = data['archive_expected']
        task = Task.get_task(task_id=expected['task_id']); task.reload()
        archive = task.artifacts['replay-rank3']
        assert archive.hash == expected['archive_sha256'] and archive.size == expected['archive_bytes']
        proof = dict(sequence='0025', numeric_report_check=data['numeric_report_check'],
                     original7_current_SHA_still_required=True, original7_local_files_opened=False,
                     registered_original_archive_size_SHA_refreshed=True, archive_expected=expected,
                     all_saved_small_outputs_remote_SHA_passed=True,
                     all_manifest_members_and_original_gzip_remote_SHA_passed=True,
                     source_and_final_full_join_still_required=True, Mac_numeric_or_SHA_work=False,
                     full_scoped_acceptance=False, full46_accepted=False,
                     priority_training_admitted=False, model_or_oracle_reexecuted=False, automatic_retry=False)
        (out/'terminal-outputs-complete-source-seven-pending.json').write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps(proof))
    except BaseException as exc:
        (out/'collection-failure.json').write_text(json.dumps(dict(error=str(exc),automatic_retry=False,partial_outputs_preserved=True))+'\n')
        raise


if __name__ == '__main__':
    main()
