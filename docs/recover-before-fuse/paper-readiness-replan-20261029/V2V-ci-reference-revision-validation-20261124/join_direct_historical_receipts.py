"""Join unchanged direct CI trajectories to their previously qualified six receipts."""
import gzip
import json
import os
import tempfile
import tarfile
from pathlib import Path
from prepare_control_census import ClearML, ROOT, digest, encoded, metadata_for, save_once
from prepare_direct_ci_batches import CATALOG, CATALOG_SHA, verify_result
from collect_revised_unit_receipts import FLAGS


def read_review(c, row, path):
    n=row['unit']
    data=path.read_bytes()
    review=json.loads(gzip.decompress(data))
    task=c.get_task(path.parent.name)
    art=metadata_for(task,f'unit{n}-direct-ci-review')
    sha=digest(data)
    assert sha==art['hash'] and len(data)==art['content_size']
    assert review['task']==task['id'] and review['unit']==n and review['catalog_sha256']==CATALOG_SHA
    assert review['worker']==task['last_worker']
    if task['status']=='stopped':
        # Only reuse a unit receipt already pinned by a downstream registration.
        records = (
            (ROOT/f'historical-unit{n}-raw-task.json','review_sha256'),
            (ROOT/'revised-direct-historical-joins'/f'unit{n}-revised-source-join.json','review_sha256'),
            (ROOT/f'unit{n}-production-host-task.json','prior_receipt_sha256'),
        )
        assert any(p.is_file() and json.loads(p.read_bytes())[field]==sha for p,field in records)
    else:
        assert task['status'] in ('completed','in_progress')
    r=review['review']
    verify_result(row,r)
    return r,task,sha


def a100_repeat_review(c, row):
    from prepare_a100_four_unit_batch import WORKERS, ENTRY
    from prepare_direct_ci_batches import RECORD, SAMPLE, collect, sample_receipt, IMAGE
    from prepare_same_sequence_ci_controls import assignments

    n = row['unit']
    registration = json.loads((ROOT/'a100-parallel-35-52-75-78.json').read_bytes())
    batch = c.get_task(registration['task'])
    assert batch['parent'] == registration['parent'] and batch['script']['entry_point'] == ENTRY
    assert digest(batch['script']['diff'].encode()) == registration['source_sha256']
    original = json.loads((ROOT/f'unit{n}-production-host-task.json').read_bytes())
    unit, source_id, pin, _, entry = next(m for m in registration['members'] if m[0] == n)
    assert (unit, source_id, pin, entry) == (n, original['task'], original['source_sha256'], 'main')
    script = assignments(batch['script']['diff'], {'MEMBERS','WORKERS'})
    assert script['WORKERS'] == WORKERS and [list(m) for m in script['MEMBERS']] == registration['members']
    assert batch['container']['image'] == IMAGE and original['producer'] == row['producer']
    if batch['status'] == 'stopped':
        # A sibling can be stopped after this unit's receipt has already been registered.
        pin_file = ROOT/f'historical-unit{n}-raw-task.json'
        if not pin_file.is_file():
            return None
        pin = json.loads(pin_file.read_bytes())
        artifacts = {a['key']:a for a in batch['execution'].get('artifacts', [])}
        receipt = artifacts.get(f'unit{n}-direct-ci-review')
        if receipt is None or receipt['hash'] != pin['review_sha256'] or pin['unit'] != n:
            return None
    elif batch['status'] not in ('in_progress','completed'):
        return None
    assert batch['last_worker'] in WORKERS
    package = json.loads(RECORD.read_bytes())['package_sha256']
    found = collect(c, batch, dict(units=[n], placement_workers=WORKERS), {n:row},
                    package, sample_receipt(c,c.get_task(SAMPLE)), admission_key=f'unit{n}-direct-ci-worker-admission')
    if not found:
        return None
    base = ROOT/'direct-ci-registered-readbacks'
    name = f'unit{n}-direct-ci-review.json.gz'
    prior, _, prior_sha = read_review(c, row, base/original['parent']/name)
    assert prior_sha == original['prior_receipt_sha256']
    result = read_review(c, row, base/batch['id']/name)
    repeat = result[0]
    assert prior['inputs'] == repeat['inputs']
    assert all(prior['late_replay'][k] == repeat['late_replay'][k] for k in ('late_histories','intermediate_CI_calls'))
    if repeat['requires_recursive_candidate_replay']:
        return None
    if repeat['requires_roundoff_review']:
        from join_reviewed_roundoff import review
        checked, _ = review(n, digest((ROOT/'project-acceptance-reference.json').read_bytes()))
        assert checked['prior_sha'] == result[2] and checked['prior_task'] == batch['id']
        assert checked['archive'] == dict(row['archive'], task=row['producer'])
        assert checked['database_sha256'] == row['database']['sha256']
    return result


def direct_review(c, catalog, n):
    from group_production_host_repeats import A100_REPEAT_UNITS
    if n in A100_REPEAT_UNITS and n in catalog:
        return a100_repeat_review(c, catalog[n])
    paths=list((ROOT/'direct-ci-registered-readbacks').glob(f'*/unit{n}-direct-ci-review.json.gz'))
    if not paths or n not in catalog:
        return None
    if len(paths)==1:
        result=read_review(c,catalog[n],paths[0])
    else:
        comparison=ROOT/f'unit{n}-production-host-comparison.json'
        if len(paths)!=2 or not comparison.exists():
            return None
        record=json.loads((ROOT/f'unit{n}-production-host-task.json').read_bytes())
        comp=json.loads(comparison.read_bytes())
        assert all(comp[k]==v for k,v in record.items())
        cases={path.parent.name:path for path in paths}
        from group_production_host_repeats import resolve
        individual=c.get_task(record['task'])
        actual=resolve(c,n,individual)
        assert actual['id']==comp.get('repeat_task',record['task'])
        assert set(cases)=={record['parent'], actual['id']} and record['units']==[n]
        prior,first,prior_sha=read_review(c,catalog[n],cases[record['parent']])
        result=read_review(c,catalog[n],cases[actual['id']])
        repeat,task,repeat_sha=result
        assert individual['parent']==first['id']
        if first['status']!='completed' or task['status']!='completed':
            return None
        assert digest(individual['script']['diff'].encode())==record['source_sha256']
        assert first['last_worker']==record['prior_worker'] and task['last_worker']==comp['worker']
        producer=c.get_task(catalog[n]['producer'])
        assert producer['id']==record['producer'] and producer['last_worker']==record['production_worker']
        assert task['last_worker'].rsplit(':',1)[0]==producer['last_worker'].rsplit(':',1)[0]
        assert prior_sha==record['prior_receipt_sha256'] and repeat_sha==comp['repeat_receipt_sha256']
        assert prior['requires_roundoff_review'] and not prior['requires_recursive_candidate_replay']
        assert prior['late_replay']==comp['prior'] and repeat['late_replay']==comp['repeat']
        assert prior['inputs']==repeat['inputs']
        for key in ('late_histories','intermediate_CI_calls'):
            assert comp['prior'][key]==comp['repeat'][key]
    r,_,_=result
    if r['requires_roundoff_review'] or r['requires_recursive_candidate_replay']:
        return None
    return result


def historical_source(c, n):
    """Resolve a frozen historical case and its matching reference-applicability receipt."""
    assert digest(CATALOG.read_bytes())==CATALOG_SHA
    catalog={r['unit']:r for r in json.loads(CATALOG.read_bytes())['units']}
    if n in catalog:
        return catalog[n], direct_review(c,catalog,n)
    from direct_ci_catalog import READBACKS, SEALED, PLAN, pinned
    if n in (35,62,80):
        from prepare_historical_ci_followup import RESUMED_SHA
        from join_resumed_ci_receipts import verified_unchanged_reviews
        routes = pinned(ROOT/'historical-resumed-ci-routes.json',RESUMED_SHA)
        route, = [r for r in routes['units'] if r['unit']==n]
        case = pinned(ROOT/'validation-plan.json',PLAN)['units'][n]
        resume = route['resume']
        assert case['unit']==n and [case[k] for k in ('seed','sequence_id','delay_us')]==route['case']
        assert case['events']==resume['terminal']['events'] and case['expected_original_factor_rows']==resume['terminal']['factor_rows']
        arc = resume['archive']
        assert arc['task']==resume['task']
        row = dict(unit=n,case=case,producer=arc['task'],archive={k:arc[k] for k in ('bytes','sha256','key')},
                   database=resume['historical_database'])
        matches = list(verified_unchanged_reviews(c,{n}))
        if not matches:
            return row,None
        (unit,review,job,ref,_), = matches
        assert unit==n and review['archive']==arc and review['database_sha256']==row['database']['sha256']
        return row,(review,job,ref['sha256'])
    from prepare_same_sequence_ci_controls import controls, unchanged_controls
    if n==52:
        from prepare_control_census import BINDINGS_SHA
        bindings=pinned(ROOT/'historical-runtime-source-bindings.json',BINDINGS_SHA)
        bound,=[r for r in bindings['source_bound_units'] if r['unit']==n]
    else:
        bound=controls()[n]
    seals=pinned(READBACKS/'verified-historical-source-bindings.json',SEALED)
    seal,=[r for r in seals['units_with_metadata_and_seal_bindings'] if r['unit']==n]
    case=pinned(ROOT/'validation-plan.json',PLAN)['units'][n]
    assert case['unit']==n and all(case[k]==v for k,v in bound['case'].items())
    assert bound['registered_db']==seal['database'] and seal['seal']['sha256']==bound['seal_sha256']
    assert bound['task']==seal['archive']['task']==seal['seal']['task']
    a=seal['archive']['artifact']
    assert bound['archive']==dict(key=a['key'],bytes=a['content_size'],sha256=a['hash'])
    row=dict(unit=n,case=case,producer=bound['task'],archive=bound['archive'],database=seal['database'],
             seal={k:seal['seal'][k] for k in ('key','bytes','sha256')})
    if n!=52:
        return row,unchanged_controls(c).get(n)
    from prepare_historical_ci_followup import CENSUS, CENSUS_SCRIPT, TASK_RECORD, source, validate_census, collect
    from same_sequence_ci_worker import verify_control
    reg=json.loads(TASK_RECORD.read_bytes())
    job=c.get_task(reg['task'])
    key='unit52-ci-late-history-readback'
    if key not in {a['key'] for a in job['execution'].get('artifacts',[])}:
        return row,None
    parent=c.get_task(CENSUS)
    assert job['parent']==parent['id'] and digest(parent['script']['diff'].encode())==CENSUS_SCRIPT
    src,pack=source()
    assert job['script']['diff']==src and digest(src.encode())==reg['source_sha256']
    checked=validate_census(c,parent)
    collect(c,job,checked,pack)
    raw=(ROOT/(key+'.json')).read_bytes()
    sha=digest(raw)
    assert sha==metadata_for(job,key)['hash'] and job['status'] in ('completed','in_progress')
    proof=json.loads(raw)
    census,case_row,census_sha,_=checked
    evidence=proof['evidence']
    assert proof['worker']==job['last_worker'] and case_row==bound
    verify_control(bound,census,evidence,census_sha)
    if proof['requires_recursive_candidate_replay']:
        return row,None
    if evidence['late_histories'] and evidence['final_states_differing_at_bit_level']:
        from collect_logged_roundoff import collect
        batch = json.loads((ROOT/'logged-roundoff-fcb4d436c202.json').read_bytes())
        collect(dict(batch,units=[r for r in batch['units'] if r['unit']==n]))
        round_job = c.get_task(batch['task'])
        key = f'unit{n}-roundoff-review'
        round_meta = metadata_for(round_job,key)
        payload = (ROOT/'logged-roundoff-readbacks'/round_job['id']/(key+'.json')).read_bytes()
        accepted = json.loads(payload)
        assert digest(payload)==round_meta['hash'] and accepted['reference_sha']==digest((ROOT/'project-acceptance-reference.json').read_bytes())
        assert accepted['prior_sha']==sha and accepted['prior_task']==job['id']
        assert accepted['within_registered_tolerance'] and accepted['prior_nonbitwise_count_reproduced']
        assert accepted['database_sha256']==row['database']['sha256'] and accepted['archive']==dict(row['archive'],task=row['producer'])
        assert accepted['counts']['ci_steps']==evidence['intermediate_CI_calls']
        assert accepted['counts']['histories']==evidence['late_histories']
        job,sha = round_job,round_meta['hash']
    return row,(dict(producer=bound['task'],archive=proof['archive'],database=proof['database'],
                     production_manifest_sha256=bound['actual_manifest']['sha256'],
                     inputs=dict(events=census['events'],rows=census['observations'])),job,sha)


def first_five(c, catalog, archive, directory, decision):
    manifest=json.loads((archive/'units0-4-historical-source-bindings.json').read_bytes())
    pack=manifest['bundle']
    bundle=archive/pack['file']
    assert len(bundle.read_bytes())==pack['bytes'] and digest(bundle.read_bytes())==pack['sha256']
    with tarfile.open(bundle) as tar:
        def member(name):
            raw=tar.extractfile(name).read()
            ref=manifest['members'][name]
            assert len(raw)==ref['bytes'] and digest(raw)==ref['sha256']
            return json.loads(raw),digest(raw)
        terminal,terminal_sha=member('terminal.json')
        index,index_sha=member('index.json')
        joined=terminal['strict_case_join']
        assert terminal['observed_pipeline_exit_code']==0 and joined['exact_complete_join_per_case_loop_executed']
        assert joined['counts']['cases']==len(index['cases'])==len(joined['cases'])==5
        assert joined['index_sha256']==index_sha and joined['join_sha256']=='c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
        for h in manifest['units']:
            n=h['unit']
            review=direct_review(c,catalog,n)
            if not review:
                continue
            r,task,review_sha=review
            db=r['database']['sha256']
            assert r['producer']==h['producer'] and db==h['database_sha256']
            assert r['archive']['sha256']==h['registered_archive_sha256']
            idx,=[x for x in index['cases'] if x['database']['sha256']==db]
            case,=[x for x in joined['cases'] if x['database_sha256']==db]
            assert all(idx[k]==case[k]==catalog[n]['case'][k] for k in ('seed','sequence_id','delay_us'))
            assert h['events']==r['inputs']['events'] and h['factor_rows']==r['inputs']['rows']
            seal,_=member(f'unit{n}/registered-seal.json')
            assert seal['transport_and_event_coverage_passed'] and seal['files']['sequence-0.sqlite']['sha256']==db
            assert set(case['reports'])==set(h['report_members'])==set(FLAGS)
            pins={}
            for k,name in h['report_members'].items():
                doc,sha=member(name)
                assert doc.get('binding',doc)['database_sha256']==db
                assert sha==case['reports'][k]['sha256']==idx[k]['sha256']
                assert all(doc.get('result',doc)[flag] is True for flag in FLAGS[k])
                pins[k]=dict(member=name,sha256=sha,bundle_sha256=pack['sha256'])
            proof=dict(unit=n,reference_sha256=digest(decision),archive=r['archive'],database_sha256=db,
                       producer=r['producer'],historical_terminal=terminal_sha,historical_index=index_sha,
                       reports=pins,review_task=task['id'],review_sha256=review_sha,events=h['events'],
                       factor_rows=h['factor_rows'],coverage_rule='six historically joined reports, identical source and no revised CI activation')
            save_once(directory/f'unit{n}-revised-source-join.json',encoded(proof))
            print('revised source join',n,h['events'],h['factor_rows'])


def main():
    assert __debug__
    c=ClearML()
    archive=ROOT.parent/'V2V-clearml-readbacks-20261124'/'historical-source-recovery'
    historical=json.loads((archive/'verified-historical-source-bindings.json').read_bytes())
    decision=(ROOT/'project-acceptance-reference.json').read_bytes()
    assert json.loads(decision)['status']=='adopted' and digest(CATALOG.read_bytes())==CATALOG_SHA
    catalog={r['unit']:r for r in json.loads(CATALOG.read_bytes())['units']}
    directory=ROOT/'revised-direct-historical-joins'
    directory.mkdir(exist_ok=True)
    from prepare_same_sequence_ci_controls import unchanged_controls, controls
    same = unchanged_controls(c)
    same_rows = controls() if same else {}
    for h in historical['units_with_verified_six_check_source_bindings']:
        n=h['unit']
        review=same[n] if n in same else direct_review(c,catalog,n)
        if not review:
            continue
        r,task,review_sha=review
        registered=c.get_task(h['acceptance_task'])
        assert registered['status']=='completed'
        def receipt(ref):
            a=metadata_for(registered,ref['key'])
            raw=c.read_artifact(a)
            assert ref['task']==registered['id'] and ref['sha256']==digest(raw)==a['hash']
            assert ref['bytes']==len(raw)==a['content_size']
            return json.loads(raw)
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
        source_case=(same_rows if n in same else catalog)[n]['case']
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
                   reports=pins,review_task=task['id'],review_sha256=review_sha,events=terminal['events'],
                   factor_rows=terminal['factor_rows'],coverage_rule='six historically joined reports, identical source and no revised CI activation')
        save_once(directory/f'unit{n}-revised-source-join.json',encoded(proof))
        print('revised source join',n,terminal['events'],terminal['factor_rows'])

    first_five(c,catalog,archive,directory,decision)
    entries=[]
    for path in sorted(directory.glob('unit*-revised-source-join.json')):
        raw=path.read_bytes()
        proof=json.loads(raw)
        assert proof['reference_sha256']==digest(decision) and set(proof['reports'])==set(FLAGS)
        entries.append(dict(unit=proof['unit'],proof=str(path.relative_to(ROOT)),sha256=digest(raw),
                            events=proof['events'],factor_rows=proof['factor_rows']))
    ids={e['unit'] for e in entries}
    universe=set(json.loads(decision)['units'])
    assert len(entries)==len(ids) and ids<=universe==set(range(81))
    index=dict(scope='Confirmed revised-reference direct historical source joins; lower bound across all units',
               reference_sha256=digest(decision),target_units=len(universe),confirmed_units=len(ids),
               joins=sorted(entries,key=lambda e:e['unit']),outside_this_index=sorted(universe-ids))
    with tempfile.NamedTemporaryFile(dir=directory,delete=False) as out:
        out.write(encoded(index));out.flush();os.fsync(out.fileno())
    os.replace(out.name,directory/'coverage-index.json')


if __name__=='__main__':main()
