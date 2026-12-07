"""Mac transport/API only; all SHA and report checks run on112 after real exit.

Not a full source acceptance collector: original seven-file current SHA remains
separately authorized, and this entry never opens those seven local files.
"""
from pathlib import Path
import argparse
import base64
import datetime
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
CID = '961b003474345964da4538b66b2451ace9db4e32b5edbc3fa240c6637507bb83'
FROZEN_SOURCE = '/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace'
SOURCES = {
    'inventory.py': (HERE / 'collect0016_terminal_inventory_remote.py', '8f0b1d9938bb2fad093517711d47d3cfa59b6cd0b8aaa1c5bfb2345699c518ba'),
    'reader.py': (HERE / 'check0016_terminal_reports_remote.py', '372e8b3fa3ae30822c13e5cbec752771b89f5482ccaa947fb88cefdc4efeb3b9'),
    'postcheck.py': (HERE.parent / 'teacher1337-bounded-sequence-stage-20261027/postcheck_original_rank6_completed.py', '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'),
}

REMOTE = r'''
from pathlib import Path
import sys,json,base64,hashlib,tempfile,types
p=json.load(sys.stdin)
root=Path(tempfile.mkdtemp(prefix='rbf0016-terminal-collector-'))
for name,item in p['sources'].items():
 assert name in ['inventory.py','reader.py','postcheck.py']
 raw=base64.b64decode(item['base64'],validate=True)
 assert hashlib.sha256(raw).hexdigest()==item['sha256']
 (root/name).write_bytes(raw)
m=types.ModuleType('pinned_terminal_inventory')
exec(compile((root/'inventory.py').read_bytes(),str(root/'inventory.py'),'exec'),m.__dict__)
result=m.collect(root/'reader.py',root/'postcheck.py',Path(p['frozen_source_root']))
c=json.loads((m.ROOT/'first0016-complete-cache-candidate-contract.json').read_bytes())
result['archive_expected']={k:c[k] for k in ['task_id','archive_sha256','archive_bytes']}
result['remote_collector_source_stage']=str(root)
print(json.dumps(result))
'''

VERIFY_SAVED = r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin)
for name,a in p['files'].items():
 raw=base64.b64decode(a['base64'],validate=True)
 assert len(raw)==a['bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256']
print(json.dumps(dict(saved_small_files_streamed_back_to112_SHA_passed=True,
 files={n:{k:a[k] for k in ['bytes','sha256']} for n,a in p['files'].items()},
 source_payload_stored_on112=False,numeric_oracles_reexecuted=False)))
'''


def call(code, payload):
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
         'lbin@10.100.35.112', 'python3 -c ' + shlex.quote(code)],
        input=json.dumps(payload), text=True, capture_output=True, timeout=240)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def saved_path(root, name):
    rel = Path(name)
    assert not rel.is_absolute() and rel.parts and '..' not in rel.parts
    path = root / rel
    assert not any(p.is_symlink() for p in (path, *path.parents))
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not any(p.is_symlink() for p in (out, *out.parents))
    # A still-running observation does not consume the terminal collection slot.
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                        'lbin@10.100.35.112', 'docker inspect ' + shlex.quote(CID)],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    inspect = json.loads(r.stdout)[0]
    assert inspect['Id'] == CID
    if inspect['State']['Running']:
        print(json.dumps(dict(pending_original_container_exit=True,
                              collection_attempt_started=False, state=inspect['State'])))
        return
    out.mkdir(exist_ok=False)
    (out / 'attempt-start.json').write_text(json.dumps(dict(
        at=datetime.datetime.now().astimezone().isoformat(), CID=CID,
        observed_state=inspect['State'], original7_not_opened=True,
        Mac_numeric_or_SHA_work=False), indent=2) + '\n')
    try:
        payload = dict(frozen_source_root=FROZEN_SOURCE, sources={
            name: dict(base64=base64.b64encode(path.read_bytes()).decode(), sha256=sha)
            for name, (path, sha) in SOURCES.items()})
        data = call(REMOTE, payload)
        (out / 'remote-inventory-and-payload.json').write_text(json.dumps(data) + '\n')
        for name, item in data['files'].items():
            path = saved_path(out / 'readback', name)
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = base64.b64decode(item['base64'], validate=True)
            assert len(raw) == item['bytes']
            with path.open('xb') as stream:
                stream.write(raw)
        # Do not hash on Mac: reopen actual saved files and stream those bytes.
        actual = {'files': {name: dict(bytes=item['bytes'], sha256=item['sha256'],
                  base64=base64.b64encode(saved_path(out / 'readback', name).read_bytes()).decode())
                  for name, item in data['files'].items()}}
        saved_proof = call(VERIFY_SAVED, actual)
        (out / 'saved-small-files-remote-SHA.json').write_text(json.dumps(saved_proof, indent=2) + '\n')
        from clearml import Task
        expected = data['archive_expected']
        task = Task.get_task(task_id=expected['task_id'])
        task.reload()
        archive = task.artifacts['replay-rank7']
        assert archive.hash == expected['archive_sha256'] and archive.size == expected['archive_bytes']
        proof = dict(at=datetime.datetime.now().astimezone().isoformat(), sequence='0016',
                     numeric_report_check=data['numeric_report_check'],
                     registered_original_archive_size_SHA_refreshed=True,
                     archive_expected=expected, original7_current_SHA_still_required=True,
                     original7_local_files_opened=False,
                     all_saved_small_outputs_remote_SHA_passed=True,
                     all_manifest_members_and_original_gzip_remote_SHA_passed=True,
                     remote_collector_source_stage=data['remote_collector_source_stage'],
                     source_and_final_full_join_still_required=True,
                     Mac_numeric_or_SHA_work=False, full_scoped_acceptance=False,
                     full46_accepted=False, priority_training_admitted=False,
                     model_or_oracle_reexecuted=False, automatic_retry=False)
        (out / 'terminal-outputs-complete-source-seven-pending.json').write_text(json.dumps(proof, indent=2) + '\n')
        print(json.dumps(proof))
    except BaseException as exc:
        (out / 'collection-failure.json').write_text(json.dumps(dict(
            at=datetime.datetime.now().astimezone().isoformat(), error=str(exc),
            automatic_retry=False, partial_outputs_preserved=True), indent=2) + '\n')
        raise


if __name__ == '__main__':
    main()
