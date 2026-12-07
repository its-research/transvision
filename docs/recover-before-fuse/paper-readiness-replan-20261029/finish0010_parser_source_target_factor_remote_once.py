"""Unactivated0010 final collection. No Mac SHA, model, oracle or report computation."""
from pathlib import Path
import argparse
import base64
import importlib.util
import json

HERE = Path(__file__).absolute().parent
SOURCE7 = HERE / '0010-original7-remote-stream-SHA-first-once'
OUT = HERE / '0010-final-source-target-factor-remote-first-once'

REMOTE = r'''
from pathlib import Path
import sys,json,base64,hashlib,tempfile,types,subprocess,datetime
p=json.load(sys.stdin)
own=base64.b64decode(p['controller_source'],validate=True)
assert hashlib.sha256(own).hexdigest()==p['expected_controller_SHA256']
pins={
 'inventory.py':'0d813596299852ab751fc853706b7ffc9ca5dcb42661fde5fe5ce4ff667dafba',
 'reader.py':'0404b59ea6602724d4ebbc7c09b18fe4c1ea9c79c3645a268d23adc9e6ef0a51',
 'postcheck.py':'61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc',
 'source-receipts.py':'e8d3acf738d02bcde158f0cfd13bcd19f6e62d9f9a7815ce9c7b11fc1a8bbde4',
 'stream-controller.py':'396549747aad3e94a5e8229e6fa91bf5d798dfb4cabaf5e231cba6bb5d32f624',
 'stream-helper.py':'93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547',
 'transport.py':'94bce33d35f419d3d10dbf9f0ceb159a44a5c3dfea06a4bbb5c45a8e248e2e54'}
assert set(p['sources'])==set(pins)
stage=Path(tempfile.mkdtemp(prefix='rbf0010-final-source-join-'))
for name,value in p['sources'].items():
 raw=base64.b64decode(value,validate=True);assert hashlib.sha256(raw).hexdigest()==pins[name]
 (stage/name).write_bytes(raw)
def module(name):
 m=types.ModuleType(name);exec(compile((stage/name).read_bytes(),str(stage/name),'exec'),m.__dict__);return m
inventory=module('inventory.py')
assert json.loads((inventory.ROOT/'numeric-launch.json').read_bytes())==p['original_launch']
x=json.loads(subprocess.check_output(['docker','inspect',p['cid']],text=True))[0]
assert x.get('RestartCount',0)==0
fresh=inventory.collect(stage/'reader.py',stage/'postcheck.py',Path(p['frozen_source_root']),p['cid'],p['started'])
names=['authorization.json','actual-start.json','complete-original7-remote-stream-SHA.json']+['stream-'+str(i)+'-exit.json' for i in range(7)]
assert set(p['receipts'])==set(names)
receipts={};receipt_SHA={}
for name,value in p['receipts'].items():
 raw=base64.b64decode(value,validate=True);receipts[name]=json.loads(raw)
 receipt_SHA[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
checker=module('source-receipts.py')
prep_raw=base64.b64decode(p['source_preparation'],validate=True)
assert hashlib.sha256(prep_raw).hexdigest()=='8563160ae7111d8cee91b89c68a9beb5cf8fd8275d0e2413482fa3b5e22a062f'
(stage/'source-plan.json').write_bytes(prep_raw)
expected=checker.read_expected_files(stage/'source-plan.json')
source_check=checker.validate_source_stream_receipts(expected,receipts['authorization.json'],receipts['actual-start.json'],receipts['complete-original7-remote-stream-SHA.json'],[receipts['stream-'+str(i)+'-exit.json'] for i in range(7)],p['current_source_stat'],fresh)
assert set(p['saved_small_files'])==set(fresh['files'])
for name,value in p['saved_small_files'].items():
 raw=base64.b64decode(value,validate=True);spec=fresh['files'][name]
 assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
c=json.loads((inventory.ROOT/'sequence0010-payload-cache-retry-contract.json').read_bytes())
assert p['archive_snapshot']=={'task_id':c['task_id'],'artifact':'replay-rank6','bytes':c['archive_bytes'],'sha256':c['archive_sha256']}
v=inventory.ROOT/'output/verification'
n=json.loads((v/'sequence-numeric-result.json').read_bytes());factor=json.loads((v/'original-factors.json').read_bytes());terminal=json.loads((v/'terminal.json').read_bytes())
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0010',seed=1337,events=124,observations=2003,
 teacher_model_improvement_labels=n['numeric']['targets']['labels'],factor_rows=2003,
 actual_container_exit_code=0,actual_SSH_exit_code=0,all_small_outputs_and_source_SHA_read_back=True,
 source_gzip_full_SHA_reread_on112=True,registered_original_archive_size_SHA_refreshed=True,
 all7_original_source_members_current_SHA_reread=True,source_SHA_method='approved original7 stream to112; independent receipt and current source identity checks',
 original_six_numeric_oracles_passed=True,postconditions=fresh['numeric_report_check']['original_postconditions'],
 source_bound_structural_parser_optimization=json.loads((v/'structural-parse-optimization.json').read_bytes()),
 original_factor_report=factor['factor_report'],semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
 contract_SHA=fresh['contract_sha256'],target_report=p['saved_target_report_path'],
 target_report_SHA=fresh['files']['output/verification/sequence-numeric-result.json']['sha256'],
 source_stream_receipt_SHA=receipt_SHA,source_receipt_check=source_check,
 final_controller_SHA256=p['expected_controller_SHA256'],remote_code_stage=str(stage),
 source_preserved=True,existing0060_and_A100_unmodified=True,full46_accepted=False,
 priority_training_admitted=False,model_improvement_not_identity_risk=True,formal_resource_comparison=False,
 automatic_retry=False,numeric_or_model_reexecuted=False,Mac_numeric_or_SHA_work=False,
 original_container_state=fresh['state'],reported_numeric_elapsed_seconds=terminal['elapsed_seconds'])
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
        assert not any(p.is_symlink() for p in (path,*path.parents)) and path.is_file()
        s = path.stat(); assert s.st_size == item['bytes']
        result[str(path)] = [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    return result


def archive_snapshot():
    from clearml import Task
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd'); task.reload()
    a = task.artifacts['replay-rank6']
    return dict(task_id=task.id,artifact='replay-rank6',bytes=a.size,sha256=a.hash)


def prepare_legacy_readback(bridge, readback, inventory):
    """Copy small bytes only; all SHA and original report gates stay on112."""
    pins = {}
    for name, item in inventory['files'].items():
        assert type(item['bytes']) is int and 0 <= item['bytes'] <= 2 * 1024**2
        source = bridge.saved_path(readback / 'readback', name)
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
    ap.add_argument('--terminal-readback',type=Path,required=True)
    ap.add_argument('--authorization',type=Path,required=True)
    ap.add_argument('--expected-controller-sha256',required=True)
    args = ap.parse_args()
    grant = json.loads(args.authorization.read_bytes())
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert SOURCE7.is_dir() and not (SOURCE7/'failure.json').exists()
    readback = args.terminal_readback.absolute()
    assert readback.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not (readback/'collection-failure.json').exists()
    assert json.loads((readback/'terminal-outputs-complete-source-seven-pending.json').read_bytes())['sequence']=='0010'
    names=['actual-start.json','complete-original7-remote-stream-SHA.json']+['stream-'+str(i)+'-exit.json' for i in range(7)]
    assert all((SOURCE7/name).is_file() for name in names)
    assert (SOURCE7/'authorization.json').read_bytes()==args.authorization.read_bytes()
    spec=importlib.util.spec_from_file_location('transport_only0010',HERE/'collect0010_parser_outputs_via112_once.py')
    bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
    expected=json.loads((HERE/'0010-original7-remote-stream-source-preparation-20261101.json').read_bytes())['original_files']
    before=source_identities(expected)
    assert before==json.loads((SOURCE7/'actual-start.json').read_bytes())['source_identities']
    original_launch,cid,started=bridge.validated_launch(
        json.loads((readback/'original-numeric-launch-receipt.json').read_bytes()),
        json.loads((readback/'original-start-observation.json').read_bytes()))
    OUT.mkdir(exist_ok=False)
    try:
        (OUT/'attempt-start.json').write_text(json.dumps(dict(source7_attempt=str(SOURCE7),terminal_readback=str(readback),Mac_numeric_or_SHA_work=False))+'\n')
        sources={name:base64.b64encode(path.read_bytes()).decode() for name,(path,_) in bridge.SOURCES.items()}
        for name,file in {'source-receipts.py':'check0010_parser_source7_stream_receipts_remote.py',
                          'stream-controller.py':'stream0010_parser_source_SHA_via112_once.py',
                          'stream-helper.py':'remote_stdin_sha_readonly.py',
                          'transport.py':'collect0010_parser_outputs_via112_once.py'}.items():
            sources[name]=base64.b64encode((HERE/file).read_bytes()).decode()
        old=json.loads((readback/'remote-inventory-and-payload.json').read_bytes())
        prepare_legacy_readback(bridge, readback, old)
        archive=archive_snapshot()
        payload=dict(source_preparation=base64.b64encode((HERE/'0010-original7-remote-stream-source-preparation-20261101.json').read_bytes()).decode(),
                     controller_source=base64.b64encode(Path(__file__).read_bytes()).decode(),
                     expected_controller_SHA256=args.expected_controller_sha256,sources=sources,
                     receipts={'authorization.json':base64.b64encode(args.authorization.read_bytes()).decode(),
                               **{name:base64.b64encode((SOURCE7/name).read_bytes()).decode() for name in names}},
                     current_source_stat=before,original_launch=original_launch,cid=cid,started=started,
                     frozen_source_root=bridge.FROZEN_SOURCE,archive_snapshot=archive,
                     saved_small_files={name:base64.b64encode(bridge.saved_path(OUT/'readback',name).read_bytes()).decode() for name in old['files']},
                     saved_target_report_path=str(OUT/'readback/output/verification/sequence-numeric-result.json'))
        result=bridge.call(REMOTE,payload)
        assert source_identities(expected)==before==result['expected_source_identities']
        assert archive_snapshot()==archive
        proof=OUT/'first0010-complete-source-target-factor-readback.json'
        with proof.open('x') as stream:
            json.dump(result['proof'],stream,indent=2);stream.write('\n')
        seal=bridge.call(SEAL,{'proof':base64.b64encode(proof.read_bytes()).decode()})
        assert source_identities(expected)==before
        with (OUT/'complete-join-receipt.json').open('x') as stream:
            json.dump(dict(proof_path=str(proof),proof_remote_SHA=seal,original7_stat_postcheck=True,
                           archive_metadata_postcheck=True,same_original_numeric_attempt=True,
                           Mac_numeric_or_SHA_work=False,full46_accepted=False,priority_training_admitted=False),stream,indent=2)
            stream.write('\n')
        print(json.dumps(dict(proof_path=str(proof),proof_remote_SHA=seal,
                              single_sequence_source_target_factor_join_passed=True,full46_accepted=False)))
    except BaseException as exc:
        with (OUT/'failure.json').open('x') as stream:
            json.dump(dict(error=str(exc),automatic_retry=False,outputs_preserved=True),stream)
        raise


if __name__=='__main__':
    main()
