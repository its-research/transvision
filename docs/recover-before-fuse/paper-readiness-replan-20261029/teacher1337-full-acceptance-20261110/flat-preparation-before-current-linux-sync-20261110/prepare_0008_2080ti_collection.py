"""Bind unused collection/index preparations to the actual 2080 Ti producer."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import sys

R=Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def encoded(v):return (json.dumps(v,indent=2)+'\n').encode()


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    assert not (R/'0008-clearml-complete-readback-once').exists()
    assert not (R/'0008-index26-launch-once.json').exists()
    attempt=json.loads((R/'0008-four-gpu-attempt-once.json').read_bytes())
    assert attempt['task_id']=='5c26a913590b41f88e5088804de59f3e'
    assert attempt['entry_SHA256']=='6da98c6ee900d5a4cd5db874b3bf0eceb675bc2ba936c2cab92a7177b2eaf185'
    names=['clearml_collection_transport_adapter.py','0008-collection-preparation.json',
           'join0008_clearml_index26.py','archive_0008_evidence_on112.py','prepare_0008_index.py',
           '0008-index26-mount-plan.json','0008-index26-preparation.json']
    before={n:(R/n).read_bytes() for n in names}
    backup=R/'0008-collection-before-2080ti-route-20261110';backup.mkdir()
    for n,raw in before.items():
        with (backup/n).open('xb') as s:s.write(raw)
    old_adapter='2a765f4ba79078152939b0127eee33c4ecd546d3e29e8c82fd742fa9d860d4c9'
    assert sha(R/'clearml_collection_transport_adapter.py')==old_adapter
    adapter=before['clearml_collection_transport_adapter.py'].decode()
    a="'10.100.34.130-5090:gpu0,1,2,3', '10.100.34.130-5090:gpu4,5,6,7'"
    b="'ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7'"
    assert adapter.count(a)==1;adapter=adapter.replace(a,b)
    assert adapter.replace(b,a)==before['clearml_collection_transport_adapter.py'].decode()
    (R/'clearml_collection_transport_adapter.py').write_text(adapter)
    generator=(R/'prepare_0008_collection.py').read_text()
    changes=[("ClearML_worker='10.100.34.130-5090:gpu4,5,6,7'","ClearML_worker='ubuntu26-2:gpu0,1,2,3'"),
             ("('ClearML_worker','ubuntu26-2:gpu0,1,2,3')","('ClearML_worker','10.100.34.130-5090:gpu4,5,6,7')"),
             ('0008-four-gpu-preparation-v2.json','0008-four-gpu-preparation-v3.json'),
             ('1f41b8dbc7ca26d822a1d46a309a925cb787ca825098dc8dbb69ab82f887ca55',attempt['entry_SHA256']),
             ('0008-existing-stage-whole-archive-new-reader-check.json','0008-existing-stage-whole-archive-v3-reader-check.json'),
             ('0008-collection-preparation.json','0008-collection-preparation-v3.json'),
             ('positive_transport_controls=2','positive_transport_controls=3')]
    for old,new in changes:
        assert generator.count(old)==1
        generator=generator.replace(old,new)
    line='    a.transport_gate(good)\n'
    assert generator.count(line)==1
    generator=generator.replace(line,line+"    other=copy.deepcopy(good);other['ClearML_worker']='ubuntu26-2:gpu4,5,6,7';a.transport_gate(other)\n")
    compile(generator,'prepare_0008_collection_v3.py','exec')
    with (R/'prepare_0008_collection_v3.py').open('x') as s:s.write(generator)
    subprocess.run([sys.executable,str(R/'prepare_0008_collection_v3.py')],check=True)
    prepared=json.loads((R/'0008-collection-preparation-v3.json').read_bytes())
    assert prepared['producer_entry_SHA256']==attempt['entry_SHA256']
    assert prepared['positive_transport_controls']==3 and len(prepared['negative_transport_controls'])==21
    prepared.update(existing_dispatched_Task_id=attempt['task_id'],
                    previous_unused_preparation_SHA256=hashlib.sha256(before['0008-collection-preparation.json']).hexdigest(),
                    actual_numeric_results_still_required=True)
    (R/'0008-collection-preparation.json').write_bytes(encoded(prepared))
    new_adapter=sha(R/'clearml_collection_transport_adapter.py')
    for name in ['join0008_clearml_index26.py','prepare_0008_index.py']:
        raw=before[name].decode();assert raw.count(old_adapter)==1
        (R/name).write_text(raw.replace(old_adapter,new_adapter))
    archive=before['archive_0008_evidence_on112.py'].decode()
    for old,new in [('0008-four-gpu-preparation-v2.json','0008-four-gpu-preparation-v3.json'),
                    ('0008-four-gpu-synthetic-controls-v2.json','0008-four-gpu-synthetic-controls-v3.json'),
                    ('sequence0008_four_gpu_entry_v2.py','sequence0008_four_gpu_entry_v3.py'),
                    ('run_0008_four_gpu_v2.py','run_0008_four_gpu_v3.py')]:
        assert archive.count(old)==1
        archive=archive.replace(old,new)
    (R/'archive_0008_evidence_on112.py').write_text(archive)
    for name in [n for n in names if n.endswith('.py')]:compile((R/name).read_bytes(),name,'exec')
    plan=json.loads(before['0008-index26-mount-plan.json'])
    plan['entry_SHA256']=sha(R/'join0008_clearml_index26.py')
    (R/'0008-index26-mount-plan.json').write_bytes(encoded(plan))
    prep=json.loads(before['0008-index26-preparation.json'])
    prep.update(entry_SHA256=plan['entry_SHA256'],adapter_SHA256=new_adapter,mount_plan_SHA256=sha(R/'0008-index26-mount-plan.json'))
    prep['script_SHA256']={name:sha(R/name) for name in prep['script_SHA256']}
    prep['actual_producer_route_preparation']=str(R/'0008-route-only-2080ti-preparation.json')
    (R/'0008-index26-preparation.json').write_bytes(encoded(prep))
    proof=dict(at=datetime.datetime.now().astimezone().isoformat(),existing_Task_id=attempt['task_id'],
        actual_entry_SHA256=attempt['entry_SHA256'],collector_SHA256=sha(R/'collect_0008_clearml.py'),
        before_SHA256={n:hashlib.sha256(raw).hexdigest() for n,raw in before.items()},
        after_SHA256={n:sha(R/n) for n in names},superseded_preparation_bytes_preserved=str(backup),
        transport_route_positive_controls=3,transport_negative_controls=21,
        original_stage_archive_and_all20_members_reverified=True,
        original_six_predicates_and_factor_tolerances_unchanged=True,
        active_Task_not_modified=True,numeric_results_not_yet_collected=True,formal_index_advanced=False)
    with (R/'0008-2080ti-collection-index-preparation.json').open('xb') as s:s.write(encoded(proof))
    print(json.dumps(proof))


if __name__=='__main__':main()
