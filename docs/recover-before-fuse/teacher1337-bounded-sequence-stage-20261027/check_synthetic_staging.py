"""Bounded synthetic archive checks only. Never reads original experiment archives."""
from pathlib import Path
import copy,hashlib,io,json,tarfile,datetime
import stage_verified_sequence as stage
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'synthetic-checks';OUT.mkdir(exist_ok=False)
NAMES=['audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json']
def make(name,alter=None):
    root=OUT/name;root.mkdir();archive=root/'rank.tar.gz';records=[]
    with tarfile.open(archive,'w:gz') as t:
        for sid in ['0000','0001']:
            for leaf in NAMES:
                path=f'rank-0/{sid}/{leaf}';data=(path+'\n').encode()*9
                rec={'name':path,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()};records.append(rec)
                item=tarfile.TarInfo(path);item.size=len(data);t.addfile(item,io.BytesIO(data))
        if alter=='duplicate':
            data=b'duplicate';item=tarfile.TarInfo('rank-0/0000/plan.json');item.size=len(data);t.addfile(item,io.BytesIO(data))
        if alter=='traversal':
            data=b'escape';item=tarfile.TarInfo('../outside');item.size=len(data);t.addfile(item,io.BytesIO(data))
    inv={'archive_bytes':archive.stat().st_size,'archive_sha256':stage.digest(archive),'files':records}
    return root,archive,inv
results=[]
for name in ['valid','derived-member-SHA','bad-archive-SHA','bad-member-SHA','missing-inventory-member','duplicate','traversal']:
    root,archive,inv=make(name,alter=name);before=stage.digest(archive)
    if name=='derived-member-SHA':inv['files'][0].pop('sha256')
    if name=='bad-archive-SHA':inv['archive_sha256']='0'*64
    if name=='bad-member-SHA':inv['files'][0]['sha256']='0'*64
    if name=='missing-inventory-member':inv['files'].append({'name':'rank-0/0001/missing','bytes':1})
    output=root/'stage';error=None
    try:r=stage.stage_sequence(archive,inv,0,'0000',output,0)
    except (AssertionError,ValueError,tarfile.TarError) as e:error=type(e).__name__
    should_pass=name in ['valid','derived-member-SHA'];assert (error is None)==should_pass
    assert archive.exists() and stage.digest(archive)==before
    if should_pass:
        assert r['ready'] and len(r['staged_members'])==7
        assert all(x['archive_member'].startswith('rank-0/0000/') for x in r['staged_members'])
        assert {x.name for x in output.iterdir()}==set(NAMES)|{'staging-started.json','staging-ready.json'}
        assert not any('0001' in x.name for x in output.iterdir())
    else:assert not (output/'staging-ready.json').exists()
    results.append({'case':name,'expected_success':should_pass,'actual_success':error is None,'error_type':error,'source_bytes_preserved':True,'no_unselected_sequence_staged':should_pass})
assert not (OUT/'outside').exists()
report={'at':datetime.datetime.now().astimezone().isoformat(),'cases':results,'all_passed':True,'tool_sha256':stage.digest(Path(stage.__file__)),'real_large_archive_read':False,'numeric_execution':False,'disk_peak_admitted':False,'scratch_retirement_implemented':False,'all_synthetic_inputs_and_failure_outputs_preserved':True}
(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
