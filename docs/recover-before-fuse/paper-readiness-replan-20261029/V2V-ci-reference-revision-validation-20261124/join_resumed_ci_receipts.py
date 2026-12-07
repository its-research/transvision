"""Carry a completed six-check join forward only after the same resumed trajectory is verified."""
import json

from collect_revised_unit_receipts import FLAGS
from prepare_control_census import ROOT, digest, encoded, metadata_for, save_once
from collect_verified_coverage import INVENTORY, update as verified_historical_coverage
from prepare_resumed_ci_reviews import FIRST, assignments, build, verify_charge_program, collect, collect_numerical


def verified_unchanged_reviews(c, units=None, *, roundoff_units=()):
    charges = {d['task']:d for d in (json.loads(p.read_bytes()) for p in ROOT.glob('resumed-activation-task-*.json'))}
    for path in sorted(ROOT.glob('resumed-ci-successor-*.json')):
        reg = json.loads(path.read_bytes())
        if units is not None and not set(reg['units']).intersection(units):
            continue
        from prepare_resumed_step_retry import resolve
        original = c.get_task(reg['task'])
        job, attempt = resolve(c,original,reg)
        if job['status'] not in ('in_progress','completed'):
            continue
        keys = {a['key'] for a in job['execution'].get('artifacts',[])}
        ready = [n for n in reg['units'] if f'unit{n}-resumed-ci-review' in keys]
        if not ready or 'resumed-ci-admission' not in keys:
            continue
        src = job['script']['diff']
        reviews = assignments(src,{'REVIEWS'})['REVIEWS']
        if reg.get('optimized_trio_ci'):
            from prepare_trio_resumed_ci import verify
            verify(c, job, reg)
        else:
            assert original['parent']==FIRST and original['script']['diff']==build(c.get_task(FIRST)['script']['diff'],reviews,allow_3090=bool(reg.get('tested_3090_groups')))
        assert digest(original['script']['diff'].encode())==reg['source_sha256']
        assert digest(src.encode())==attempt['source_sha256'] and set(reviews)==set(map(str,reg['units']))
        charge = c.get_task(reg['charge_task'])
        origin = charges[charge['id']]
        verify_charge_program(c,charge,origin)
        assert set(ready)<=set(collect(c,charge,origin['units']))
        collect_numerical(c,job,charge,attempt)
        for n in ready:
            if units is not None and n not in units:
                continue
            key = f'unit{n}-resumed-ci-review'
            data = (ROOT/'resumed-ci-numerical-readbacks'/job['id']/(key+'.json')).read_bytes()
            a = metadata_for(job,key)
            assert digest(data)==a['hash'] and len(data)==a['content_size']
            r = json.loads(data)
            if r['requires_recursive_replay'] or (r['requires_roundoff_review'] and n not in roundoff_units):
                continue
            manifest = (ROOT/'resumed-activation-inputs'/f'unit{n}.json').read_bytes()
            assert digest(manifest)==reviews[str(n)]['manifest_sha256']==r['manifest_sha256']
            ref = dict(task=job['id'],key=key,sha256=a['hash'],bytes=len(data))
            yield n,r,job,ref,reviews[str(n)]['charge']


def historical_rows(c,root,units):
    from collect_verified_coverage import collect as read_join,INVENTORY_SHA,subset_batches
    inventory=INVENTORY.read_bytes()
    assert digest(inventory)==INVENTORY_SHA
    catalog=json.loads(inventory)['units']
    batches=subset_batches(root,c.get_task)
    rows={}
    for batch in batches:
        if set(units).intersection(batches[batch][0]):
            for row in read_join(batch,catalog,root,c.get_task,c.read_artifact,batches[batch]):
                n=row['unit']
                if n in units:
                    assert n not in rows
                    rows[n]=row
    return rows


def verified_pair_roundoff(c,revision):
    from collect_logged_roundoff import collect as collect_roundoff
    from prepare_pair_resumed_roundoff import RECORD, TEMPLATE, WIDTH, WORKERS, build as build_pair, inputs
    if not RECORD.exists():
        return {}
    reg=json.loads(RECORD.read_bytes())
    job=c.get_task(reg['task'])
    if job['status']!='completed':
        return {}
    parent,rows=inputs(c)
    decision=(ROOT/'project-acceptance-reference.json').read_bytes()
    assert digest(decision)==revision and reg['units']==rows and reg['processes_per_unit']==WIDTH
    assert job['last_worker'] in WORKERS and job['parent']==reg['parent']==parent['id']
    assert job['container']==parent['container']
    source=build_pair(c.get_task(TEMPLATE)['script']['diff'],rows,decision.decode())
    assert job['script']['diff']==source and digest(source.encode())==reg['source_sha256']
    assert job['script']['entry_point']=='resumed_roundoff.py'
    constants=assignments(source,{'STAGE','PROGRAM'})
    stage_sha=digest(json.dumps(constants['STAGE'],sort_keys=True).encode())
    records=collect_roundoff(reg,c)
    assert set(records)=={row['unit'] for row in rows}
    result={}
    for row in rows:
        n=row['unit']
        r,ref=records[n]
        assert r['program_sha']==digest(constants['PROGRAM'].encode()) and r['stage_sha']==stage_sha
        assert r['prior_nonbitwise_count_reproduced'] and r['prior_nonbitwise']==row['prior_differing']
        assert r['reference_sha']==revision and r['tolerance']==json.loads(decision)['trace_tolerance']
        assert set(r['rank_receipts'])==set(map(str,range(WIDTH)))
        assert r['counts']['evaluated_prefix_steps']>0
        assert set(r['peaks'])=={'recursive_frozen_qr_mean','recursive_frozen_qr_covariance',
            'frozen_archive_mean','frozen_archive_covariance','qr_archive_mean','qr_archive_covariance'}
        assert all(0<=peak['fraction_of_tolerance']<=1 for peak in r['peaks'].values())
        result[n]=(row['prior'],ref)
    return result


def collect_unchanged_resumed(c, revision, units=None):
    entries = {}
    old = None
    rounding=verified_pair_roundoff(c,revision) if units is None or set(units).intersection((50,59)) else {}
    if units is None or set(units).intersection((5,23,32)):
        from prepare_trio_resumed_roundoff import readback
        rounding.update(readback(c, revision))
    for n,r,job,numerical_ref,charges in verified_unchanged_reviews(c,units,roundoff_units=rounding):
        if old is None:
            root = ROOT.parent/'V2V-clearml-readbacks-20261124'
            if units is None:
                view = verified_historical_coverage(root,INVENTORY.read_bytes(),c.get_task,c.read_artifact)
                old = {row['unit']:row for row in view['newly_joined']}
            else:
                old = historical_rows(c,root,units)
        if n not in old:
            continue
        row = old[n]
        arc = r['archive']
        assert arc['task']==row['producer'] and arc['key']==f'unit{n}-complete-resume'
        assert row['archive']=={k:arc[k] for k in ('bytes','sha256')}
        assert r['database_sha256']==row['database_sha256']
        assert r['inputs']['events']==row['events'] and r['inputs']['rows']==row['factor_rows']
        proof = json.loads((root/row['join']/(row['proof']['key']+'.json')).read_bytes())
        assert set(proof['sources'])==set(FLAGS)
        for kind, ref in proof['sources'].items():
            raw = (root/row['join']/(ref['key']+'.json')).read_bytes()
            report = json.loads(raw)
            assert digest(raw)==ref['sha256'] and len(raw)==ref['bytes']
            assert all(report.get('result',report)[k] is True for k in FLAGS[kind])
        binding = dict(unit=n,reference_sha256=revision,historical_join=row,reports=proof['sources'],
                           numerical_review=numerical_ref,
                           activation_charges=charges,manifest_sha256=r['manifest_sha256'])
        mode='resumed_six_checks_and_verified_unchanged_ci'
        if r['requires_roundoff_review']:
            prior,ref=rounding[n]
            assert prior==numerical_ref
            binding['roundoff_review']=ref
            mode='resumed_six_checks_and_verified_roundoff'
        out = encoded(binding)
        dest = ROOT/'revised-receipt-readbacks'/f'unit{n}-resumed-joined-{digest(out)}.json'
        save_once(dest,out)
        assert n not in entries
        entries[n]=dict(unit=n,mode=mode,task=job['id'],
            database_sha256=row['database_sha256'],events=row['events'],factor_rows=row['factor_rows'],
            proof=str(dest.relative_to(ROOT)),sha256=digest(out))
    return entries
