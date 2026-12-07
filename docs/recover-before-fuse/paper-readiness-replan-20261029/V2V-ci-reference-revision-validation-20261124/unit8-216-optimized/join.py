"""Join the unchanged unit 8 trajectory to its six original independent reports."""
import gzip
import hashlib
import json
from pathlib import Path

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify(folder):
    load=lambda name:json.loads((folder/name).read_bytes())
    sha=lambda name:digest((folder/name).read_bytes())
    spec=load('sources.json')
    h=spec['historical']
    n=8
    FLAGS=spec['flags']
    decision=(folder/'decision.json').read_bytes()
    catalog={8:spec['catalog']}
    assert h['unit']==8 and set(h['reports'])==set(FLAGS)
    def receipt(ref):
        body=(folder/ref['sha256']).read_bytes()
        assert ref['task']==h['acceptance_task'] and digest(body)==ref['sha256'] and len(body)==ref['bytes']
        return json.loads(body)
    top=load('terminal.json')
    end=load('unit8-terminal.json')
    pre=load('preflight.json')
    assert top['status']==end['status']=='passed' and top['units']==[8] and top['terminals']['8']==sha('unit8-terminal.json')
    assert end['preflight_sha256']==sha('preflight.json') and pre['runner_sha256']==spec['runner_sha256']
    assert pre['rank_sha256']==spec['rank_sha256'] and pre['admission_sha256']==sha('direct-ci-worker-admission.json')
    review_sha=sha('unit8-direct-ci-review.json.gz')
    assert end['report_sha256']==review_sha
    wrapper=json.loads(gzip.decompress((folder/'unit8-direct-ci-review.json.gz').read_bytes()))
    r=wrapper['review']
    assert wrapper['unit']==r['unit']==n and wrapper['worker']==end['worker']==pre['worker']
    assert wrapper['admission_sha256']==pre['admission_sha256'] and wrapper['catalog_sha256']==spec['catalog_sha256']
    assert r['archive']==catalog[n]['archive'] and r['database']==catalog[n]['database'] and r['producer']==catalog[n]['producer']
    assert not r['requires_roundoff_review'] and not r['requires_recursive_candidate_replay']
    assert r['late_replay']['nonpositive_intermediates']==r['late_replay']['final_states_differing_at_bit_level']==0
    terminal=receipt(h['terminal'])
    joined=receipt(h['join'])
    index,=receipt(h['index'])['cases']
    collection=receipt(h['collection'])
    case,=joined['cases']
    assert joined['original_per_case_loop_AST_unchanged'] and joined['original_join_sha256']=='c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
    assert terminal[f'complete_unit{n}_six_independent_checks_passed'] and terminal['exact_full81_per_case_assertions_passed']
    assert terminal['observed_supervisor_exit_code']==0 and terminal['complete_case_for_future_full81_join']==index
    assert terminal['actual_production_runtime_manifest_sha256']==r['production_manifest_sha256']
    db=r['database']['sha256']
    assert db==case['database_sha256']==index['database']['sha256']==terminal['database']['sha256']
    assert terminal['unit_index']==n and set(case['reports'])==set(FLAGS)
    source_case=catalog[n]['case']
    assert all(case[k]==index[k]==terminal[k]==source_case[k] for k in ('seed','sequence_id','delay_us'))
    assert terminal['events']==r['inputs']['events'] and terminal['factor_rows']==r['inputs']['rows']
    assert collection['task']==r['producer'] and collection['all_registered_artifacts_full_SHA'] and collection['all_replay_members_full_SHA']
    a=collection['artifacts']['complete-unit-archive']
    assert (a['sha256'],a['bytes'])==(r['archive']['sha256'],r['archive']['bytes'])
    for k in FLAGS:
        ref=h['reports'][k]
        doc=receipt(ref)
        assert doc.get('binding',doc)['database_sha256']==db
        assert ref['sha256']==case['reports'][k]['sha256']==index[k]['sha256']
        assert all(doc.get('result',doc)[flag] is True for flag in FLAGS[k])
    pins={k:{z:v[z] for z in ('task','key','sha256','bytes')} for k,v in h['reports'].items()}
    proof=dict(unit=n,reference_sha256=digest(decision),archive=r['archive'],database_sha256=db,
               producer=r['producer'],historical_join=h['join']['sha256'],historical_terminal=h['terminal']['sha256'],
               reports=pins,review_task=wrapper['task'],review_sha256=review_sha,events=terminal['events'],
               factor_rows=terminal['factor_rows'],coverage_rule='six historically joined reports, identical source and no revised CI activation')
    return proof

if __name__=='__main__':
    import sys
    p=Path(sys.argv[1]); data=json.dumps(verify(p),sort_keys=True,indent=2).encode()+b'\n'; dest=p/'unit8-source-join.json'
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)
