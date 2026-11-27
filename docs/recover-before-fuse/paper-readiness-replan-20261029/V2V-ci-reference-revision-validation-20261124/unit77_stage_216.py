"""Stage registered unit-77 receipts and the frozen strict join at 216."""
from pathlib import Path
import json
import subprocess

from collect_revised_coverage import CoverageReader, ROOT
from prepare_a100_5_23_32_35 import logged_charge_engine
from join_216_stage import SSH, put as remote_put
from prepare_control_census import digest, metadata_for
from start_revised_structure_causal import replace_once

REMOTE='/run/media/lbin/data/recover-before-fuse/V2V-unit77-acceptance-join-20261127'
TEMPLATE='70e3a26a2465467781001a969aa97cfc'
TEMPLATE_SHA='26bd434c5366f3dc8a75993782e6b7a4fa767760f40aa5be1fef92b5e4bb5902'
ROUTES={'raw':'9d81e342b7dd45d29e0e75f184163db3','factors':'9d81e342b7dd45d29e0e75f184163db3',
        'structure':'e1a36665840a4ef58a544bdb144cb91b','causal':'b7d728d006454cab88685837a34bbd5f',
        'conditional_action_search':'b7d728d006454cab88685837a34bbd5f'}
READER='67175ab3dbe149a59d77606a8b710e8e'


def sources():
    manifest=ROOT/'resumed-activation-inputs/unit77.json'
    files={p:(ROOT/p).read_bytes() for p in ('unit77_revision_216.py','unit77_launch_216.py',
           'charge_rank_steps.py','charge_branch_cache.py','roundoff_216.py','replay_activation_charges.py','scan_ci_state_charges.py')}
    files['unit77.json']=manifest.read_bytes()
    for row in json.loads(files['unit77.json'])['intervals']:
        name=row['forest_path'];files[name]=(manifest.parent/name).read_bytes();assert digest(files[name])==row['forest_sha256']
    engine=replace_once(logged_charge_engine(),'dir=path.parent','dir=Path(\'/clearml_agent_cache\')')
    engine=replace_once(engine,'from charge_rank_steps import CachedComponent, RankSteps',
                        'from charge_rank_steps import RankSteps\n    from charge_branch_cache import ReusedBranches as CachedComponent')
    files['parallel_activation_charges.py']=engine.encode()
    files['decision.json']=(ROOT/'project-acceptance-reference.json').read_bytes()
    return files


def stage():
    c=CoverageReader();job=c.get_task(TEMPLATE);s=job['script']['diff'];assert digest(s.encode())==TEMPLATE_SHA
    files=sources();files['registered-join.py']=s.encode()
    refs={}
    def receipt(tid,key,name):
        t=c.get_task(tid); assert t['status']=='completed'
        a=metadata_for(t,key);raw=c.read_artifact(a);assert len(raw)==a['content_size'] and digest(raw)==a['hash']
        files[name]=raw;refs[name]=dict(task=tid,key=key,bytes=len(raw),sha256=digest(raw))
    for k,tid in ROUTES.items():receipt(tid,f'unit77-independent-{k}',k+'.json')
    receipt(READER,'unit77-independent-archive-readback','archive-readback.json')
    receipt(ROUTES['structure'],'unit77-structural-checkpoint-history-readback','structure-history.json')
    spec=json.loads(files['unit77.json'])
    a=metadata_for(c.get_task(spec['archive']['task']),spec['archive']['key'])
    assert (a['hash'],a['content_size'])==(spec['archive']['sha256'],spec['archive']['bytes'])
    for row in spec['intervals']:
        source=row['source_receipt'];meta=metadata_for(c.get_task(source['task']),source['key'])
        assert (meta['hash'],meta['content_size'])==(source['sha256'],source['bytes'])
    src=json.loads(files['archive-readback.json'])
    assert src['producer']==spec['archive']['task'] and src['database']['sha256']==spec['database_sha256'] and src['all_event_ids_and_serialized_outputs_verified']
    files['stage.json']=json.dumps(dict(template=TEMPLATE,template_sha256=TEMPLATE_SHA,refs=refs,
        files={name:digest(raw) for name,raw in files.items()},archive=spec['archive']),sort_keys=True).encode()
    subprocess.run([*SSH,f'mountpoint -q /run/media/lbin/data && umask 077 && mkdir -p {REMOTE}/inputs'],check=True)
    for name,raw in files.items():remote_put(name,raw,remote_root=REMOTE)
    from unit77_seal_216 import RUNNERS
    for name in RUNNERS:
        path=ROOT.parent/'V2V-fresh-state-multicore-20261125'/name if name=='parallel_fresh_state.py' else ROOT/name
        body=path.read_bytes()
        if name=='parallel_fresh_state.py':
            assert digest(body)=='66125a0d2aca959101433349f3059e3b08cbc85b2179283cd7568479d243e17c'
        remote_put(name,body,remote_root=REMOTE)
    relative='V2V-independent-raw-context-inputs-20261023/run_frozen_semantic_check.py'
    semantic=(Path('/Volumes/Data/test/recover-before-fuse')/relative).read_bytes()
    pin='1098ffb148e906b8b26269b51e2622fcb891d2a1eed92fb25cfdf76246fd345f'
    assert digest(semantic)==pin
    dest=f'{REMOTE}/authority/{relative}'
    subprocess.run([*SSH,f'mkdir -p {dest.rsplit("/",1)[0]} && if ! test -e {dest}; then (umask 077; set -C; cat >{dest}); fi'],input=semantic,check=True)
    assert subprocess.check_output([*SSH,f'sha256sum {dest}']).decode().split()[0]==pin
    print('staged',len(files),'files',digest(files['stage.json']),flush=True)


if __name__=='__main__':stage()
