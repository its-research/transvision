"""Issue the revised unit-68 join and extend a verified coverage snapshot on 216."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile

BASE=Path(__file__).resolve().parents[1]
HOST='lbin-LEGION-REN7000K-26IOB'
REV='ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
DB='9e717766071e947474a37c5eeb67c938959c4723f3b813ba4b88e43d80b8909e'
OLD='5a7c9d868e54432785b4591dc56f6cf3'
PROOF='unit68-revised-six-check-join.json'
FOLDER='ssh216-join-readbacks/unit68'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_bytes())


def encoded(j):return (json.dumps(j,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def save(path,b):
    if path.is_file():assert path.read_bytes()==b
    else:
        with tempfile.NamedTemporaryFile(dir=path.parent) as f:
            f.write(b);f.flush();os.fsync(f.fileno())
            try:os.link(f.name,path)
            except FileExistsError:assert path.read_bytes()==b


def build(folder):
    take=lambda name: read(folder/name)
    pin=lambda name:sha(folder/name)
    stage=take('inputs/stage.json')
    assert all(pin('inputs/'+k)==v for k,v in stage['files'].items()) and pin('inputs/decision.json')==REV
    charges=take('charge/charges.json')
    assert pin('charge/charges.json')=='fc8574edc396410d3710d718e0984cc1a97de08a6b0aa29e8ae1d310b3646f45'
    assert pin('charge/stage.json')==charges['stage_sha256']==stage['charge_stage_sha256']
    assert charges['verified_per_activation'] is True and charges['workers']==8
    spec=take('charge/unit68.json')
    assert pin('charge/unit68.json')==charges['manifest_sha256']
    ci=take('result/unit68-ci-review.json');lookup=take('result/retired-prefix-lookup.json')
    assert ci['reference_applicable'] is True and ci['reference_sha256']==REV
    assert ci['charge_sha256']==pin('charge/charges.json') and ci['retired_prefix_lookup_sha256']==pin('result/retired-prefix-lookup.json')
    assert lookup['code_sha256']==pin('inputs/compare_retired_prefix_lookup.py') and min(lookup[k] for k in ('verified_rows','components','lookups','temp_index_bytes'))>0
    assert ci['host']==HOST and ci['workers']==len(ci['ranks'])==8==len({r['pid'] for r in ci['ranks']})
    assert [r['rank'] for r in ci['ranks']]==list(range(8))
    components=set()
    totals={}
    for rank in ci['ranks']:
        n=rank['rank'];path=f'result/unit68/rank-{n}-result.json';steps=f'result/steps/rank-{n}.jsonl'
        assert pin(path)==rank['sha256'] and pin(steps)==rank['steps_sha256']
        r=take(path)
        assert r['rank']==n and r['pid']==rank['pid']
        lines=[json.loads(l) for l in (folder/steps).read_bytes().splitlines()]
        assert lines[0]['phase']=='start' and lines[-1]['phase']=='complete' and all(x['unit']==68 and x['rank']==n and x['pid']==r['pid'] for x in lines)
        verified=lines[1:-1]
        assert all(x['phase']=='component_verified' for x in verified)
        assert [x['components_done'] for x in verified]==list(range(1,rank['components']+1))
        unique={x['component'] for x in verified}
        assert len(unique)==rank['components'] and not components.intersection(unique)
        components.update(unique)
        for k,v in r['counts'].items():totals[k]=totals.get(k,0)+v
    assert len(components)==ci['components']==353 and ci['counts']==totals
    frozen=ci['frozen']
    assert frozen['requires_recursive_replay'] is frozen['requires_roundoff_review'] is False
    assert frozen['late_histories']==totals['histories']==0 and frozen['logical_late_ci_steps']==totals['ci_steps']==0
    assert totals['nonpositive_or_branch_disagreement']==totals['archive_outside_tolerance']==totals['intermediate_outside_tolerance']==0
    assert frozen['non_bitwise_final_states']==totals['frozen_archive_nonbitwise']==0
    assert set(ci['witnesses'])=={'34','43'}
    assert all(w['positive_equal_input_control'] and w['matches_frozen_full_mean_and_covariance'] for w in ci['witnesses'].values())
    assert frozen['committed_state_charges']==charges['state_charges'] and frozen['retained_states']==charges['retained_states']==ci['retained_states']
    h=take('history/unit68-strict-six-check-join.json');reg=take('inputs/registered-join-readback.json')
    source=take('history/source-readback.json')
    assert reg['join_task']==OLD==source['join']['task'] and source['join']==reg['units']['68']['proof']
    assert all(pin('history/'+k)==v for k,v in source['files'].items())
    assert pin('history/unit68-strict-six-check-join.json')==source['join']['sha256']=='bdb8d4d3b57adc03815ce762a9522d3f2a083d914c417888f0aef6570ec40df5'
    assert take('history/strict-join-summary.json')['verified_cases']==[h] and h['case_acceptance_verified'] is True
    assert h['database_sha256']==source['database_sha256']==ci['database_sha256']==charges['database_sha256']==lookup['database_sha256']==DB
    arc=dict(task=h['producer'],key='unit68-complete-resume',**h['archive'])
    assert source['archive']==charges['archive']==ci['archive']==spec['archive']==arc
    a=take('history/unit68-independent-archive-readback.json')
    assert a['database']==spec['database'] and a['all_event_ids_and_serialized_outputs_verified'] and a['sqlite_quick_check']=='ok'
    assert set(h['sources'])==set(take('inputs/six-check-flags.json')) and len(h['sources'])==6
    for kind,ref in h['sources'].items():
        file=folder/'history'/(ref['key']+'.json')
        assert file.stat().st_size==ref['bytes'] and sha(file)==ref['sha256']
        report=read(file);r=report.get('result',report)
        assert report.get('binding',r)['database_sha256']==DB
        assert all(r[k] is True for k in take('inputs/six-check-flags.json')[kind])
    fresh=take('history/unit68-independent-fresh_state.json')['result']
    inputs=frozen['inputs']
    assert inputs['rows']==h['rows']==a['factor_rows']==spec['case']['expected_original_factor_rows']
    assert inputs['events']==h['events']==a['events']==charges['events']==fresh['events']==spec['case']['events']
    assert fresh['states']==charges['retained_states'] and h['potential_entries']==inputs['potential_entries']
    assert all(inputs[k] is True for k in ('all_event_factor_digests_verified','all_physical_input_rows_verified','all_raw_hashes_and_scalar_columns_verified'))
    files={str(p.relative_to(folder)):sha(p) for sub in ('inputs','charge','history','result') for p in sorted((folder/sub).rglob('*')) if p.is_file()}
    return dict(unit=68,host=HOST,reference_sha256=REV,database_sha256=DB,archive=arc,case=h['case'],events=h['events'],factor_rows=h['rows'],
                retained_states=fresh['states'],predictions=fresh['predictions'],component_activations=charges['component_activations'],
                state_charges=charges['state_charges'],components=len(components),late_histories=totals['histories'],logical_ci_steps=totals['ci_steps'],
                historical_join=source['join'],sources=h['sources'],reference_applicability_verified=True,case_acceptance_verified=True,files=files)


def entry(folder):
    p=read(folder/PROOF)
    assert p==build(folder)
    return dict(unit=68,mode='ssh216_resumed_six_checks_and_verified_unchanged_ci',host=HOST,task=OLD,
                database_sha256=DB,events=p['events'],factor_rows=p['factor_rows'],proof=FOLDER+'/'+PROOF,sha256=sha(folder/PROOF))


def seal():
    assert socket.gethostname()==HOST
    target=BASE/'sealed'
    if target.exists():
        print(entry(target));return
    ch=BASE.parent/'V2V-unit68-charge-20261127'
    with tempfile.TemporaryDirectory(dir=BASE) as d:
        root=Path(d)/'sealed';root.mkdir()
        shutil.copytree(BASE/'inputs',root/'inputs')
        shutil.copytree(BASE/'history',root/'history')
        shutil.copytree(BASE/'result',root/'result')
        (root/'charge').mkdir()
        for source,name in [('result/unit68-activation-charges.json','charges.json'),('inputs/stage.json','stage.json'),('inputs/unit68.json','unit68.json')]:
            shutil.copyfile(ch/source,root/'charge'/name)
        charge=read(root/'charge/charges.json')
        for name,v in charge['step_log_sha256'].items():assert sha(ch/'result/steps'/name)==v
        spec=read(root/'charge/unit68.json')
        assert sha(ch/'cache/original.sqlite')==DB and sha(ch/'inputs/production.tar.gz')==spec['archive']['sha256']
        p=build(root)
        save(root/PROOF,encoded(p))
        save(root/'verified-entry.json',encoded(entry(root)))
        os.rename(root,target)
    print('signed-by-content unit 68',sha(target/PROOF),flush=True)


def index(directory):
    assert socket.gethostname()==HOST
    old=read(directory/'prior.json');revision=read(BASE/'inputs/decision.json')
    assert sha(BASE/'inputs/decision.json')==REV==old['reference_sha256'] and directory.name==sha(directory/'prior.json')
    e=entry(BASE/'sealed')
    by_unit={r['unit']:r for r in old['joined']}
    assert len(by_unit)==old['confirmed_units']==len(old['joined'])
    units=set(revision['units']);assert units==set(range(81)) and old['target_units']==81
    assert set(old['pending_ids'])==units-by_unit.keys()
    for r in by_unit.values():assert sha(directory/'previous-proofs'/r['sha256'])==r['sha256']
    assert all(sum(r[k] for r in by_unit.values())==old[k] for k in ('events','factor_rows'))
    assert 68 not in by_unit or by_unit[68]==e
    by_unit[68]=e
    assert len({r['database_sha256'] for r in by_unit.values()})==len(by_unit)
    updated=dict(old,confirmed_units=len(by_unit),joined=[by_unit[n] for n in sorted(by_unit)],
                 pending_ids=sorted(units-by_unit.keys()),events=sum(r['events'] for r in by_unit.values()),
                 factor_rows=sum(r['factor_rows'] for r in by_unit.values()))
    save(directory/'revised-coverage-index.json',encoded(updated))
    print('coverage',updated['confirmed_units'],updated['events'],updated['factor_rows'],flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:seal()
    else:index(Path(sys.argv[1]))
