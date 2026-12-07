"""Prepare original receipt/index checks on112; Mac only transports small files.

Run only after original0010 final source collection. Versioned strict source-protocol readers preserve original numerical assertions;
original index code object is reused in the frozen image, with their original paths.
"""
from pathlib import Path
import argparse
import base64
import datetime
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
PROTOCOL = HERE / 'teacher1337-scoped-parse-source-reader-candidate-20261031'
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PRIOR = HERE / 'original1337-sixteen-targets-sixteen-factors-current-source-join-20261101.json'
PRIOR_SHA = 'd6465e845dbbb29cca1cdec5868cd891baca3aee87b7ca3492858786df45e7af'
COLLECTION = HERE / '0010-final-source-target-factor-remote-first-once'
PROOF = COLLECTION / 'first0010-complete-source-target-factor-readback.json'
OUTPUT = HERE / 'original1337-seventeen-targets-seventeen-factors-current-source-join-20261101.json'
ATTEMPT = HERE / '0010-original-index-join-via112-first-once'
FROZEN_INDEX = HERE.parent / 'teacher1337-bounded-sequence-stage-20261027/original1337-ten-targets-ten-factors-current-source-join-20261028.json'
POST = FROZEN_INDEX.parent / 'postcheck_original_rank6_completed.py'

VERIFY_PRIOR = r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin);raw=base64.b64decode(p['bytes'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='d6465e845dbbb29cca1cdec5868cd891baca3aee87b7ca3492858786df45e7af'
v=json.loads(raw);assert v['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
assert v['full_scoped_qualified_sequences']==16 and v['required_sequences']==46
print(json.dumps({'prior_full_SHA_checked_on112':True,'prior_complete_sequences':16}))
'''

REMOTE = r'''
from pathlib import Path
import sys,json,base64,hashlib,tempfile,subprocess,datetime
p=json.load(sys.stdin)
base=Path('/Volumes/Data/test/recover-before-fuse');stage=Path(tempfile.mkdtemp(prefix='rbf0010-original-index-'));namespace=stage/'namespace';namespace.mkdir()
def mapped(name):
 q=Path(name);assert q.is_absolute() and q.is_relative_to(base) and '..' not in q.parts
 return namespace/q.relative_to(base)
pins={}
for name,item in p['files'].items():
 raw=base64.b64decode(item['base64'],validate=True);assert len(raw)==item['bytes'] and len(raw)<=2*1024**2
 h=hashlib.sha256(raw).hexdigest()
 if item['expected_SHA'] is not None:assert h==item['expected_SHA'],name
 q=mapped(name);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(raw);pins[name]={'bytes':len(raw),'sha256':h}
prior=mapped(p['prior']);assert hashlib.sha256(prior.read_bytes()).hexdigest()=='d6465e845dbbb29cca1cdec5868cd891baca3aee87b7ca3492858786df45e7af'
for name,sha in p['code_pins'].items():assert hashlib.sha256(mapped(name).read_bytes()).hexdigest()==sha
assert p['code_pins'][p['join_entry']]=='0e9fd37200d92963799dcf5b8d5c29f64b15dfbeb656cda646aaf5edb508249b'
assert p['code_pins'][p['legacy_join_entry']]=='1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
assert p['code_pins'][p['audit_entry']]=='7f103bc888f3260eca226bf6e31560478100b30896cf543719724b6fc232edb7'
assert p['code_pins'][p['legacy_audit_entry']]=='abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f'
assert p['code_pins'][p['protocol_source_entry']]=='dfb90669ea63e6040679203c93326ae9938843072cf601eac4c5c6232aa7637b'
assert p['code_pins'][p['post_entry']]=='61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
proof_raw=mapped(p['proof']).read_bytes();receipt=json.loads(mapped(p['complete_join_receipt']).read_bytes());seal=receipt['proof_remote_SHA']
assert len(proof_raw)==seal['bytes'] and hashlib.sha256(proof_raw).hexdigest()==seal['sha256'] and seal['computed_on112'] is True
for k in ['original7_stat_postcheck','archive_metadata_postcheck','same_original_numeric_attempt']:assert receipt[k] is True
proof=json.loads(proof_raw);assert proof['sequence']=='0010' and proof['final_controller_SHA256']=='f4060fedc891a5f180b4caaf62990d4de9283a3ae169e1c8d9707e3f78c7b5a8'
assert proof['all7_original_source_members_current_SHA_reread'] is True and proof['full46_accepted'] is False
accept=Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace/source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py').read_bytes()
assert hashlib.sha256(accept).hexdigest()=='7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
target=namespace/'source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py';target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(accept)
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
name='rbf0010-original-source-model-index-first-20261101'
cmd=['docker','run','--name',name,'--network=none','--user','1000:1000','--mount','type=bind,src='+str(namespace)+',dst='+str(base),'--entrypoint','/usr/bin/python3.12',image,'-B',p['join_entry'],'--prior',p['prior'],'--prior-sha256','d6465e845dbbb29cca1cdec5868cd891baca3aee87b7ca3492858786df45e7af','--receipt',p['proof'],'--output',p['output']]
run=subprocess.run(cmd,capture_output=True,text=True)
state=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
result={'at':datetime.datetime.now().astimezone().isoformat(),'remote_stage':str(stage),'container':{k:state[k] for k in ['Id','Name','Image','State']},'actual_exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'input_SHA_on112':pins,'numerical_oracles_reexecuted':False,'new_resource_caps':False,'automatic_retry':False}
if run.returncode==0:
 raw=mapped(p['output']).read_bytes();v=json.loads(raw)
 assert v['full_scoped_qualified_sequences']==17 and v['full46_accepted'] is False and v['priority_training_admitted'] is False
 result.update(index_base64=base64.b64encode(raw).decode(),index_bytes=len(raw),index_SHA256=hashlib.sha256(raw).hexdigest())
print(json.dumps(result))
'''

VERIFY_SAVED = r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin);raw=base64.b64decode(p['bytes'],validate=True)
assert len(raw)==p['size'] and hashlib.sha256(raw).hexdigest()==p['sha256']
print(json.dumps({'saved_index_full_SHA_checked_on112':True,'bytes':len(raw),'sha256':p['sha256']}))
'''


def safe(path):
    path = Path(path).absolute()
    assert path.is_relative_to(BASE)
    assert not any(p.is_symlink() for p in (path,*path.parents))
    return path


def call(code, payload):
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                        'lbin@10.100.35.112','python3 -c '+shlex.quote(code)],
                       input=json.dumps(payload),text=True,capture_output=True,timeout=240)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def small_inputs(prior, proof, complete):
    entries = {}

    def add(path, digest=None):
        path = safe(path)
        assert path.is_file() and path.stat().st_size <= 2*1024**2
        key = str(path)
        if key in entries:
            if digest is not None:assert entries[key]['expected_SHA'] in (None,digest)
            if digest is not None:entries[key]['expected_SHA'] = digest
            return
        raw = path.read_bytes()
        entries[key] = dict(bytes=len(raw),base64=base64.b64encode(raw).decode(),expected_SHA=digest)

    add(PRIOR,PRIOR_SHA)
    add(FROZEN_INDEX,'34464ca10fed71e3b1042553511d978261aa8efc87491c6ffd96a27036936f59')
    add(HERE/'join_collected_teacher1337_receipt.py','1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3')
    add(HERE/'audit_collected_teacher1337_receipt.py','abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f')
    add(POST,'61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc')
    add(PROTOCOL/'scoped_parse_source_reader.py','dfb90669ea63e6040679203c93326ae9938843072cf601eac4c5c6232aa7637b')
    add(PROTOCOL/'audit_collected_parser_receipt_candidate.py','7f103bc888f3260eca226bf6e31560478100b30896cf543719724b6fc232edb7')
    add(PROTOCOL/'join_collected_parser_receipt_candidate.py','0e9fd37200d92963799dcf5b8d5c29f64b15dfbeb656cda646aaf5edb508249b')
    for key in ('source_cohort','final_model_admission'):
        add(prior[key]['path'],prior[key]['sha256'])
    for row in prior['rows']:
        add(row['source_inventory'],row['source_inventory_SHA'])
        if row['scoped_target_report_joined']:
            add(row['report'],row['report_SHA']);add(row['audit'],row['audit_SHA'])
        if row['factor_parity_accepted']:
            if 'factor_readback' in row:add(row['factor_readback'],row['factor_readback_SHA'])
            else:add(row['factor_proof']['path'],row['factor_proof']['sha256'])
    add(PROOF,complete['proof_remote_SHA']['sha256'])
    add(COLLECTION/'complete-join-receipt.json')
    pins_path=COLLECTION/'all-small-files-SHA-readback.json';add(pins_path)
    pins=json.loads(pins_path.read_bytes())
    root=COLLECTION/'readback'
    for name,pin in pins.items():
        rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
        add(root/rel,pin['sha256'])
    assert safe(proof['target_report'])==root/'output/verification/sequence-numeric-result.json'
    return entries


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute-original-join-on112-once',action='store_true');args=ap.parse_args()
    assert args.execute_original_join_on112_once
    assert not OUTPUT.exists() and not ATTEMPT.exists()
    assert COLLECTION.is_dir() and not (COLLECTION/'failure.json').exists()
    complete=json.loads((COLLECTION/'complete-join-receipt.json').read_bytes())
    proof=json.loads(PROOF.read_bytes())
    assert proof['sequence']=='0010' and proof['all7_original_source_members_current_SHA_reread'] is True
    ATTEMPT.mkdir(exist_ok=False)
    try:
        (ATTEMPT/'start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),Mac_numeric_or_SHA_work=False))+'\n')
        prior_raw=PRIOR.read_bytes();checked=call(VERIFY_PRIOR,{'bytes':base64.b64encode(prior_raw).decode()})
        assert checked['prior_full_SHA_checked_on112'] is True
        prior=json.loads(prior_raw);files=small_inputs(prior,proof,complete)
        payload=dict(files=files,prior=str(PRIOR),proof=str(PROOF),output=str(OUTPUT),
                     complete_join_receipt=str(COLLECTION/'complete-join-receipt.json'),
                     join_entry=str(PROTOCOL/'join_collected_parser_receipt_candidate.py'),
                     audit_entry=str(PROTOCOL/'audit_collected_parser_receipt_candidate.py'),post_entry=str(POST),
                     legacy_join_entry=str(HERE/'join_collected_teacher1337_receipt.py'),
                     legacy_audit_entry=str(HERE/'audit_collected_teacher1337_receipt.py'),
                     protocol_source_entry=str(PROTOCOL/'scoped_parse_source_reader.py'),
                     code_pins={str(HERE/'join_collected_teacher1337_receipt.py'):'1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3',
                                str(HERE/'audit_collected_teacher1337_receipt.py'):'abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f',
                                str(PROTOCOL/'scoped_parse_source_reader.py'):'dfb90669ea63e6040679203c93326ae9938843072cf601eac4c5c6232aa7637b',
                                str(PROTOCOL/'audit_collected_parser_receipt_candidate.py'):'7f103bc888f3260eca226bf6e31560478100b30896cf543719724b6fc232edb7',
                                str(PROTOCOL/'join_collected_parser_receipt_candidate.py'):'0e9fd37200d92963799dcf5b8d5c29f64b15dfbeb656cda646aaf5edb508249b',
                                str(POST):'61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'})
        result=call(REMOTE,payload)
        (ATTEMPT/'original-join-observation.json').write_text(json.dumps(result)+'\n')
        assert result['actual_exit_code']==0,'Retain failure; no automatic retry'
        raw=base64.b64decode(result['index_base64'],validate=True);assert len(raw)==result['index_bytes']
        with OUTPUT.open('xb') as stream:stream.write(raw)
        saved=call(VERIFY_SAVED,{'bytes':base64.b64encode(OUTPUT.read_bytes()).decode(),'size':result['index_bytes'],'sha256':result['index_SHA256']})
        (ATTEMPT/'complete.json').write_text(json.dumps(dict(index=str(OUTPUT),saved_index_remote_SHA=saved,original_numeric_checks_preserved_by_source_protocol_bridge=True,full46_accepted=False,priority_training_admitted=False),indent=2)+'\n')
        print(json.dumps(dict(index=str(OUTPUT),saved_index_remote_SHA=saved,full46_accepted=False)))
    except BaseException as exc:
        (ATTEMPT/'failure.json').write_text(json.dumps(dict(error=str(exc),automatic_retry=False))+'\n');raise


if __name__=='__main__':
    main()
