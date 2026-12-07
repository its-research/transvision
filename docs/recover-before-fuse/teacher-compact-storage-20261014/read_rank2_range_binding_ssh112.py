"""Read completed original rank2 binding metadata and independently check pins."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from range_sqlite_candidate import canonical,digest,VerifiedRangeFile

HERE=Path(__file__).resolve().parent
REMOTE=r'''
import pathlib,base64,hashlib,json
r=pathlib.Path('/home/lbin/rbf-teacher-rank2-range-binding-20261015')
if pathlib.Path('/proc/947199').exists():
 print(json.dumps({'status':'live','PID':947199}));raise SystemExit(0)
files={};total=0
for name in ('output/range-binding.json','output/terminal.json','supervisor-terminal.json','admission.json'):
 raw=(r/name).read_bytes();total+=len(raw);assert total<2*1024**2
 files[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
print(json.dumps({'status':'terminal','files':files}))
'''


def main():
    response=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],check=True,capture_output=True)
    data=json.loads(response.stdout)
    if data['status']=='live':print(json.dumps(data));return
    out=HERE/'rank2-range-binding-readback-20261015'
    if out.exists():raise FileExistsError('prior readback preserved')
    raw={}
    for name,entry in data['files'].items():
        value=base64.b64decode(entry['base64'],validate=True)
        assert len(value)==entry['bytes'] and digest(value)==entry['sha256'];raw[name]=value
    out.mkdir()
    for name,value in raw.items():(out/Path(name).name).write_bytes(value)
    result=json.loads(raw['output/range-binding.json'])
    terminal=json.loads(raw['output/terminal.json'])
    assert terminal['status']=='completed' and terminal['result_sha256']==digest(raw['output/range-binding.json'])
    assert json.loads(raw['supervisor-terminal.json'])['returncode']==0
    assert result['status']=='completed' and result['task_id']=='da292c8e4a084b689f8b1daedbc42cbd'
    assert result['artifact_name']=='replay-rank2'
    launch=json.loads((HERE/'rank2-range-binding-launch-20261015.json').read_bytes())
    assert result['source_pins']==launch['source_pins']
    inventory=json.loads((HERE/'remaining-teacher-archive-inventory-readback-20261015/rank-2.json').read_bytes())
    assert result['independent_inventory_canonical_sha256']==digest(canonical(inventory))
    manifest=result['block_manifest']
    assert (manifest['bytes'],manifest['sha256'])==(inventory['archive_bytes'],inventory['archive_sha256'])
    assert result['block_manifest_sha256']==digest(canonical(manifest))
    with VerifiedRangeFile(None,manifest,manifest_sha256=result['block_manifest_sha256'],
            expected_archive_sha256=inventory['archive_sha256'],
            max_cache_bytes=64*1024**2,max_read_bytes=1024**2):pass
    original={f['name']:f for f in inventory['files']};bound={f['name']:f for f in result['files']}
    assert len(bound)==len(result['files'])==42 and set(original)==set(bound)
    end=0
    for member in sorted(bound.values(),key=lambda m:m['offset']):
        assert {k:member[k] for k in ('name','bytes','sha256')}==original[member['name']]
        assert type(member['offset']) is int and member['offset']>=end
        end=member['offset']+member['bytes']
    assert end<=result['decoded_archive_bytes']<=128*1024**3
    assert result['persistent_archive_bytes']==result['extracted_SQLite_bytes']==0
    summary={'status':'completed','task_id':result['task_id'],'members':42,
        'compressed_archive_bytes':manifest['bytes'],'decoded_archive_bytes':result['decoded_archive_bytes'],
        'block_manifest_sha256':result['block_manifest_sha256'],'block_count':len(manifest['blocks']),
        'binding_file_sha256':digest(raw['output/range-binding.json']),
        'binding_canonical_sha256':digest(canonical(result)),
        'source_pins':result['source_pins'],'memory_peak_bytes':result['memory_peak_bytes'],
        'real_SQLite_read_qualified':False,'scientific_acceptance':False}
    (out/'readback-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':main()
