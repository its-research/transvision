"""Finish the existing0016 collection after the separately approved source7 stream.

Mac performs transport, file-stat and ClearML metadata operations only. All SHA,
receipt consistency and original report conditions execute on112. This does not
rerun any oracle/model, change the numeric attempt, or qualify the full46 cohort.
"""
from pathlib import Path
import argparse
import base64
import importlib.util
import json

HERE = Path(__file__).absolute().parent
READBACK = HERE / '0016-terminal-outputs-via112-first-once'
SOURCE7 = HERE / '0016-original7-remote-stream-SHA-first-once'
OUT = HERE / '0016-final-source-target-factor-remote-first-once'

REMOTE = r'''
from pathlib import Path
import sys,json,hashlib,base64,tempfile,types,datetime
p=json.load(sys.stdin)
own=base64.b64decode(p['controller_source'],validate=True)
assert hashlib.sha256(own).hexdigest()==p['expected_controller_SHA256']
pins={
 'inventory.py':'8f0b1d9938bb2fad093517711d47d3cfa59b6cd0b8aaa1c5bfb2345699c518ba',
 'reader.py':'372e8b3fa3ae30822c13e5cbec752771b89f5482ccaa947fb88cefdc4efeb3b9',
 'postcheck.py':'61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc',
 'source-receipts.py':'834bf4ba938ae3761f329f8e8a5ff6b71657b16e646c102a7d88747373637acb',
 'stream-controller.py':'7cf57b1256a1053666de1860f73f14bf4c84093692241cfcc240d9de854e021e',
 'stream-helper.py':'93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'}
assert set(p['sources'])==set(pins)
root=Path(tempfile.mkdtemp(prefix='rbf0016-final-source-join-'))
for name,value in p['sources'].items():
 raw=base64.b64decode(value,validate=True);assert hashlib.sha256(raw).hexdigest()==pins[name]
 (root/name).write_bytes(raw)
def module(name):
 m=types.ModuleType(name);exec(compile((root/name).read_bytes(),str(root/name),'exec'),m.__dict__);return m
check=module('source-receipts.py')
raw=check.PREP.read_bytes();assert hashlib.sha256(raw).hexdigest()==check.PREP_SHA
expected=json.loads(raw)['original_files']
receipt_names=['authorization.json','actual-start.json','complete-original7-remote-stream-SHA.json']+['stream-'+str(i)+'-exit.json' for i in range(7)]
assert set(p['receipts'])==set(receipt_names)
receipts={};receipt_SHA={}
for name,value in p['receipts'].items():
 raw=base64.b64decode(value,validate=True);receipts[name]=json.loads(raw)
 receipt_SHA[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
source_check=check.validate_source_stream_receipts(expected,receipts['authorization.json'],receipts['actual-start.json'],receipts['complete-original7-remote-stream-SHA.json'],[receipts['stream-'+str(i)+'-exit.json'] for i in range(7)],p['current_source_stat'])
inventory=module('inventory.py')
data=inventory.collect(root/'reader.py',root/'postcheck.py',Path(p['frozen_source_root']))
assert set(p['saved_small_files'])==set(data['files'])
for name,value in p['saved_small_files'].items():
 raw=base64.b64decode(value,validate=True);spec=data['files'][name]
 assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
c=json.loads((inventory.ROOT/'first0016-complete-cache-candidate-contract.json').read_bytes())
archive=p['archive_snapshot']
assert archive=={'task_id':c['task_id'],'artifact':'replay-rank7','bytes':c['archive_bytes'],'sha256':c['archive_sha256']}
verification=inventory.ROOT/'output/verification'
n=json.loads((verification/'sequence-numeric-result.json').read_bytes())
factor=json.loads((verification/'original-factors.json').read_bytes())
terminal=json.loads((verification/'terminal.json').read_bytes())
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0016',seed=1337,events=143,observations=3469,
 teacher_model_improvement_labels=n['numeric']['targets']['labels'],factor_rows=3469,
 actual_container_exit_code=0,actual_SSH_exit_code=0,all_small_outputs_and_source_SHA_read_back=True,
 source_gzip_full_SHA_reread_on112=True,registered_original_archive_size_SHA_refreshed=True,
 all7_original_source_members_current_SHA_reread=True,source_SHA_method='approved original7 stream to112; receipt validation and current Mac identity checks',
 postconditions=data['numeric_report_check']['original_postconditions'],original_six_numeric_oracles_passed=True,
 original_factor_report=factor['factor_report'],semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
 contract_SHA=data['contract_sha256'],target_report=p['saved_target_report_path'],
 target_report_SHA=data['files']['output/verification/sequence-numeric-result.json']['sha256'],
 source_stream_receipt_SHA=receipt_SHA,source_receipt_check=source_check,
 final_controller_SHA256=p['expected_controller_SHA256'],remote_code_stage=str(root),
 source_preserved=True,existing0060_and_A100_unmodified=True,full46_accepted=False,priority_training_admitted=False,
 model_improvement_not_identity_risk=True,formal_resource_comparison=False,automatic_retry=False,
 numeric_or_model_reexecuted=False,Mac_numeric_or_SHA_work=False,
 original_container_state=data['state'],reported_numeric_elapsed_seconds=terminal['elapsed_seconds'])
print(json.dumps({'proof':proof,'expected_source_identities':receipts['actual-start.json']['source_identities']}))
'''

SEAL = r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin);raw=base64.b64decode(p['proof'],validate=True)
print(json.dumps({'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'computed_on112':True}))
'''


def source_identities(files):
    result = {}
    for item in files:
        path = Path(item['path'])
        assert path.is_relative_to('/Volumes/Data/test/recover-before-fuse')
        assert not any(p.is_symlink() for p in (path, *path.parents)) and path.is_file()
        s = path.stat()
        assert s.st_size == item['bytes']
        result[str(path)] = [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
    return result


def archive_snapshot():
    from clearml import Task
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    task.reload()
    a = task.artifacts['replay-rank7']
    return dict(task_id=task.id, artifact='replay-rank7', bytes=a.size, sha256=a.hash)


def prepare_legacy_readback(bridge, inventory):
    """Copy small bytes only; remote inventory verification remains mandatory."""
    pins = {}
    for name, item in inventory['files'].items():
        assert type(item['bytes']) is int and 0 <= item['bytes'] <= 2 * 1024**2
        source = bridge.saved_path(READBACK / 'readback', name)
        target = bridge.saved_path(OUT / 'readback', name)
        raw = source.read_bytes()
        assert len(raw) == item['bytes']
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
        pins[name] = {key: item[key] for key in ('bytes', 'sha256')}
    with (OUT / 'all-small-files-SHA-readback.json').open('x') as stream:
        json.dump(pins, stream, indent=2)
        stream.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--authorization', type=Path, required=True)
    ap.add_argument('--expected-controller-sha256', required=True)
    args = ap.parse_args()
    grant = json.loads(args.authorization.read_bytes())
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert SOURCE7.is_dir() and not (SOURCE7 / 'failure.json').exists()
    names = ['actual-start.json', 'complete-original7-remote-stream-SHA.json'] + ['stream-' + str(i) + '-exit.json' for i in range(7)]
    assert all((SOURCE7 / name).is_file() for name in names)
    spec = importlib.util.spec_from_file_location('transport_only0016', HERE / 'collect0016_outputs_via112_once.py')
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    expected = json.loads((READBACK / 'readback/source_preparation.json').read_bytes())['original_files']
    before = source_identities(expected)
    started = json.loads((SOURCE7 / 'actual-start.json').read_bytes())
    assert before == started['source_identities']
    OUT.mkdir(exist_ok=False)
    try:
        (OUT / 'attempt-start.json').write_text(json.dumps(dict(source7_attempt=str(SOURCE7), authorization=str(args.authorization), Mac_numeric_or_SHA_work=False), indent=2) + '\n')
        sources = {name: base64.b64encode(path.read_bytes()).decode() for name, (path, _) in bridge.SOURCES.items()}
        sources.update({name: base64.b64encode((HERE / file).read_bytes()).decode() for name, file in {
            'source-receipts.py': 'check0016_source7_stream_receipts_remote.py',
            'stream-controller.py': 'stream0016_source_SHA_via112_once.py',
            'stream-helper.py': 'remote_stdin_sha_readonly.py'}.items()})
        original_inventory = json.loads((READBACK / 'remote-inventory-and-payload.json').read_bytes())
        prepare_legacy_readback(bridge, original_inventory)
        archive = archive_snapshot()
        payload = dict(controller_source=base64.b64encode(Path(__file__).read_bytes()).decode(),
                       expected_controller_SHA256=args.expected_controller_sha256, sources=sources,
                       receipts={'authorization.json': base64.b64encode(args.authorization.read_bytes()).decode(),
                                 **{name: base64.b64encode((SOURCE7 / name).read_bytes()).decode() for name in names}},
                       current_source_stat=before, archive_snapshot=archive,
                       frozen_source_root=bridge.FROZEN_SOURCE,
                       saved_small_files={name: base64.b64encode(bridge.saved_path(OUT / 'readback', name).read_bytes()).decode() for name in original_inventory['files']},
                       saved_target_report_path=str(OUT / 'readback/output/verification/sequence-numeric-result.json'))
        result = bridge.call(REMOTE, payload)
        assert source_identities(expected) == before == result['expected_source_identities']
        assert archive_snapshot() == archive
        proof = OUT / 'first0016-complete-source-target-factor-readback.json'
        with proof.open('x') as f:
            json.dump(result['proof'], f, indent=2)
            f.write('\n')
        seal = bridge.call(SEAL, {'proof': base64.b64encode(proof.read_bytes()).decode()})
        assert source_identities(expected) == before
        with (OUT / 'complete-join-receipt.json').open('x') as f:
            json.dump(dict(proof_path=str(proof), proof_remote_SHA=seal, original7_stat_postcheck=True,
                           archive_metadata_postcheck=True, same_original_numeric_attempt=True,
                           Mac_numeric_or_SHA_work=False, full46_accepted=False,
                           priority_training_admitted=False), f, indent=2)
            f.write('\n')
        print(json.dumps(dict(proof_path=str(proof), proof_remote_SHA=seal,
                              single_sequence_source_target_factor_join_passed=True,
                              full46_accepted=False, priority_training_admitted=False)))
    except BaseException as exc:
        with (OUT / 'failure.json').open('x') as f:
            json.dump(dict(error=str(exc), automatic_retry=False, outputs_preserved=True), f, indent=2)
            f.write('\n')
        raise


if __name__ == '__main__':
    main()
