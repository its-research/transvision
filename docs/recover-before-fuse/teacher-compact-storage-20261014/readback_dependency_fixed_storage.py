"""Read small terminal records; never starts, stops, or deletes remote work.

Admits complete one-member storage receipts. This does not rehash the large
sealed artifact again and cannot grant teacher numeric or cohort acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import launch_real_virtual_storage_dependency_fixed_candidate_ssh112 as entry
from readback_sequence0010_cached_numeric import strict_json, finite

FILES = ('qualification-contract.json','supervision/policy.json',
    'supervision/input-admission.json','supervision/guard/watch-start.json',
    'supervision/guard/terminal.json','supervision/supervisor-terminal.json',
    'output/job-terminal.json','output/qualified/compact.sqlite.storage.json',
    'output/qualified/storage-qualification.json','output/qualified/terminal.json')
CONTRACT_SHA = '7a25836394a71eadb4cb3967d03eb2a06c37c8b5b959d7159d7a07ac98e2fb69'
CONTAINER = 'e2d228ee2476fbc0992969e37c82de52afc47f2becd4ef7b63b88975622d357f'


def metadata():
    raw=entry.CONTRACT.read_bytes()
    assert entry.digest(raw)==CONTRACT_SHA
    contract=strict_json(raw)
    entry.verify_contract(contract)
    raw=Path(contract['binding_path']).read_bytes()
    assert entry.digest(raw)==contract['binding_file_sha256']
    binding=strict_json(raw)
    assert entry.digest(entry.canonical(binding))==contract['binding_canonical_sha256']
    member=next(m for m in binding['files'] if m['name']==contract['member_name'])
    return contract,member


def validate(bundle,contract,member):
    if not __debug__:
        raise RuntimeError('terminal gates require normal Python')
    assert bundle['root']==entry.REMOTE and bundle['container_id']==CONTAINER
    state=bundle['container_state']
    assert state['Running'] is False and state['ExitCode']==0 and state['OOMKilled'] is False
    assert bundle['supervisor_absent'] is True and bundle['raw_compact_absent'] is True
    assert bundle['SQLite_journals_absent'] is True
    assert set(bundle['files'])==set(FILES)
    values={};hashes={}
    for name,spec in bundle['files'].items():
        raw=spec['text'].encode('utf-8')
        assert len(raw)==spec['bytes']<=1024**2 and entry.digest(raw)==spec['sha256']
        values[name]=strict_json(raw);finite(values[name]);hashes[name]=spec['sha256']
    remote_contract=values[FILES[0]]
    assert remote_contract==contract
    policy,admission,watch,guard,supervisor=[values[n] for n in FILES[1:6]]
    assert policy['container_id']==admission['container_id']==watch['container_id']==guard['container_id']==supervisor['container_id']==CONTAINER
    assert policy['contract_sha256']==hashes[FILES[0]]
    assert guard['policy_sha256']==watch['policy_sha256']==hashes[FILES[1]]
    assert policy['CPU']==0 and policy['wall_seconds']==14400
    assert policy['image']==contract['resource_contract']['image']
    assert policy['job_root']==entry.REMOTE
    assert admission['guard_ready_before_request'] is True
    assert admission['guard_PID']==watch['guard_PID']==supervisor['guard_PID']==976215
    assert watch['original_process_PID']==policy['container_PID']==976195
    assert admission['deadline_unix']==watch['deadline_unix']==guard['deadline_unix']
    assert guard['action']=='original_process_exited_without_intervention'
    for record in (guard,supervisor):
        assert record['final_state']['ExitCode']==0 and record['final_state']['Running'] is False
    assert supervisor['status']=='container_terminal' and supervisor['outcome']=='container_exited'
    assert supervisor['request_started'] is True
    from datetime import datetime
    start=datetime.fromisoformat(state['StartedAt'].replace('Z','+00:00')).timestamp()
    finish=datetime.fromisoformat(state['FinishedAt'].replace('Z','+00:00')).timestamp()
    assert 0<=finish-start<=14400 and finish<=admission['deadline_unix']
    job,compact,proof,terminal=[values[n] for n in FILES[6:]]
    assert job['status']==terminal['status']=='completed'
    assert job['storage_result_sha256']==terminal['storage_qualification_sha256']==hashes[FILES[8]]
    assert terminal['own_verified_compact_scratch_released'] is True
    assert proof['kind']=='single_original_teacher_virtual_storage_qualification_candidate_v1'
    assert proof['task_id']==contract['task_id'] and proof['archive_sha256']==contract['archive_sha256']
    assert proof['source_binding_canonical_sha256']==contract['binding_canonical_sha256']
    assert proof['member']==member and proof['compaction']==compact
    assert compact['source_sha256']==member['sha256'] and compact['source_bytes']==member['bytes']
    assert compact['source_member_name']==member['name']
    assert compact['source_binding_canonical_sha256']==contract['binding_canonical_sha256']
    assert compact['algorithm_origin_sha256']=='fce8ef35bfb2cfa9f1e1aacf25ff01d47722c04c4dca2bc4aeb7f4603360422a'
    assert compact['all_witness_raw_bytes_equal'] is True
    assert compact['tables']==proof['independent_tables'] and compact['tables']
    assert type(proof['independent_witnesses']) is int and proof['independent_witnesses']==compact['witnesses']>0
    encoding=proof['encoding'];cap=contract['resource_contract']['max_compact_bytes']
    assert encoding['encoding']=='gzip'
    assert encoding['decoded_sha256']==compact['output_sha256']
    assert encoding['decoded_bytes']==compact['output_bytes'] and 0<encoding['decoded_bytes']<=cap
    assert 0<encoding['stored_bytes']<=cap
    assert bundle['sealed_file_bytes']==encoding['stored_bytes']
    assert bundle['sealed_file_ordinary'] is True
    index=proof['read_metrics']['index']
    assert index['CRC_checks_enabled'] is True and index['automatic_index_rebuild_disabled'] is True
    assert index['random_read_buffered_prefetch_bypassed'] is True
    assert index['completed_scan_binding_sha256']==contract['binding_canonical_sha256']
    assert proof['original_database_extracted'] is proof['original_archive_saved'] is False
    for record in (guard,supervisor,job,compact,proof,terminal):
        assert record['scientific_acceptance'] is False
    assert proof['full_cohort_qualified'] is proof['full_teacher_target_acceptance'] is False
    assert job['full_teacher_target_acceptance'] is terminal['full_teacher_target_acceptance'] is False
    return {'status':'passed','scope':'one complete original member storage receipt validation only',
        'original_member_sha256':member['sha256'],'original_member_bytes':member['bytes'],
        'witnesses':proof['independent_witnesses'],'typed_tables':len(proof['independent_tables']),
        'decoded_compact_sha256':encoding['decoded_sha256'],'decoded_compact_bytes':encoding['decoded_bytes'],
        'sealed_sha256_from_full_in_job_readback':encoding['stored_sha256'],
        'sealed_file_full_SHA_recomputed_by_this_readback':False,
        'sealed_file_size_rechecked':True,'receipt_sha256':hashes,
        'teacher_numeric_qualified':False,'full_cohort_qualified':False,'scientific_acceptance':False}


REMOTE = r'''
import sys,json,pathlib,subprocess,hashlib
p=json.load(sys.stdin);r=pathlib.Path(p['root']);cid=p['container_id']
info=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert info['Id']==cid and not info['State']['Running']
assert not pathlib.Path('/proc/976102').exists(),'original supervisor not yet exited'
files={}
for name in p['files']:
 f=r/name;assert f.is_file() and not any(v.is_symlink() for v in (f,*f.parents))
 assert f.stat().st_size<=1024**2;raw=f.read_bytes();files[name]={'text':raw.decode('utf-8'),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
raw=r/'output/qualified/compact.sqlite';sealed=r/'output/qualified/compact.sqlite.gz'
ordinary=sealed.is_file() and not any(v.is_symlink() for v in (sealed,*sealed.parents))
assert ordinary
print(json.dumps({'root':str(r),'container_id':cid,'container_state':info['State'],
 'supervisor_absent':True,'raw_compact_absent':not raw.exists(),
 'SQLite_journals_absent':not any(pathlib.Path(str(raw)+s).exists() for s in ('-journal','-wal','-shm')),
 'files':files,'sealed_file_ordinary':ordinary,'sealed_file_bytes':sealed.stat().st_size}))
'''


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('entry requires normal Python')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    contract,member=metadata()
    assert not args.output.exists(),'preserve previous readback'
    request={'root':entry.REMOTE,'container_id':CONTAINER,'files':FILES}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
        input=json.dumps(request),capture_output=True,text=True,timeout=30)
    run.check_returncode()
    bundle=strict_json(run.stdout);args.output.mkdir()
    for name,spec in bundle['files'].items():
        path=args.output/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(spec['text'].encode('utf-8'))
    summary=validate(bundle,contract,member)
    (args.output/'readback-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
