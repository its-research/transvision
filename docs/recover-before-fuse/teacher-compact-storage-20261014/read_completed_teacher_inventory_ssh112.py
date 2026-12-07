"""Independently collect complete inventory metadata, never archive bodies."""
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
REMOTE=r'''
import pathlib,json,hashlib,base64
root=pathlib.Path('/home/lbin/rbf-teacher-remaining-archive-inventory-20261015')
if pathlib.Path('/proc/941181').exists():
 print(json.dumps({'status':'live','PID':941181}));raise SystemExit(0)
names=['supervisor-terminal.json','admission.json','output/inventory.json']
names+=['output/rank-'+str(r)+'.json' for r in (1,2,3,4,5,7)]
data={};total=0
for name in names:
 raw=(root/name).read_bytes();total+=len(raw);assert total<1024**2
 data[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
print(json.dumps({'status':'terminal','PID':941181,'files':data}))
'''


def main():
    response=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],check=True,capture_output=True)
    remote=json.loads(response.stdout)
    if remote['status']=='live':print(json.dumps(remote));return
    out=HERE/'remaining-teacher-complete-inventory-readback-20261015'
    if out.exists():raise FileExistsError('prior readback preserved; inspect it')
    decoded={}
    for name,entry in remote['files'].items():
        raw=base64.b64decode(entry['base64'],validate=True)
        assert len(raw)==entry['bytes'] and hashlib.sha256(raw).hexdigest()==entry['sha256']
        decoded[name]=raw
    out.mkdir()
    for name,raw in decoded.items():(out/Path(name).name).write_bytes(raw)
    assert json.loads(decoded['supervisor-terminal.json'])['returncode']==0
    coverage_raw=(HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes()
    assert hashlib.sha256(coverage_raw).hexdigest()=='276f8179f5a0dbff39a791f3563eb0a2a0a82575581aed8bcbac0505ec799e84'
    coverage=json.loads(coverage_raw);aggregate=json.loads(decoded['output/inventory.json'])
    assert aggregate['task_id']==coverage['task_id'] and aggregate['status']=='completed'
    assert aggregate['extracted_bytes']==0 and aggregate['scientific_acceptance'] is False
    ranks={r['rank']:r for r in aggregate['ranks']}
    assert set(ranks)=={1,2,3,4,5,7} and len(ranks)==len(aggregate['ranks'])
    databases=[]
    for rank,result in ranks.items():
        independent=json.loads(decoded['output/rank-'+str(rank)+'.json'])
        assert result==independent
        prior=HERE/'remaining-teacher-archive-inventory-readback-20261015'/('rank-'+str(rank)+'.json')
        if prior.exists():assert prior.read_bytes()==decoded['output/rank-'+str(rank)+'.json']
        expected=coverage['registered_artifacts']['replay-rank'+str(rank)]
        assert (result['archive_sha256'],result['archive_bytes'])==(expected['sha256'],expected['bytes'])
        assert result['extracted_bytes']==0
        files={f['name']:f for f in result['files']};assert len(files)==len(result['files'])
        assert sum(f['bytes'] for f in files.values())==result['unpacked_file_bytes']
        for f in files.values():
            assert len(f['sha256'])==64 and all(c in '0123456789abcdef' for c in f['sha256'])
            if f['name'].endswith('.sqlite'):databases.append(dict(f,rank=rank))
    metadata_pins={n:{'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()} for n,raw in decoded.items()}
    report={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status':'completed','task_id':coverage['task_id'],'ranks':sorted(ranks),
        'registered_compressed_bytes':sum(r['archive_bytes'] for r in ranks.values()),
        'unpacked_file_bytes':sum(r['unpacked_file_bytes'] for r in ranks.values()),
        'file_members':sum(len(r['files']) for r in ranks.values()),'databases':databases,
        'oversize_16GiB_materialized_DBs':[f for f in databases if f['bytes']>16*1024**3],
        'metadata_pins':metadata_pins,'persistent_archive_bytes':0,'extracted_bytes':0,
        'full_teacher_target_acceptance':False,'scientific_acceptance':False}
    (out/'readback-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'completed','ranks':report['ranks'],
        'file_members':report['file_members'],'unpacked_file_bytes':report['unpacked_file_bytes'],
        'oversize_16GiB_DBs':len(report['oversize_16GiB_materialized_DBs']),
        'aggregate_sha256':metadata_pins['output/inventory.json']['sha256']}))


if __name__=='__main__':main()
