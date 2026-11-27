"""Carry a completed six-check join forward only after the same resumed trajectory is verified."""
import json

from collect_revised_unit_receipts import FLAGS
from prepare_control_census import ROOT, digest, encoded, metadata_for, save_once
from collect_verified_coverage import INVENTORY, update as verified_historical_coverage
from prepare_resumed_ci_reviews import FIRST, assignments, build, verify_charge_program, collect, collect_numerical


def verified_unchanged_reviews(c, units=None):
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
            if r['requires_roundoff_review'] or r['requires_recursive_replay']:
                continue
            manifest = (ROOT/'resumed-activation-inputs'/f'unit{n}.json').read_bytes()
            assert digest(manifest)==reviews[str(n)]['manifest_sha256']==r['manifest_sha256']
            ref = dict(task=job['id'],key=key,sha256=a['hash'],bytes=len(data))
            yield n,r,job,ref,reviews[str(n)]['charge']


def collect_unchanged_resumed(c, revision):
    entries = {}
    old = None
    for n,r,job,numerical_ref,charges in verified_unchanged_reviews(c):
        if old is None:
            root = ROOT.parent/'V2V-clearml-readbacks-20261124'
            view = verified_historical_coverage(root,INVENTORY.read_bytes(),c.get_task,c.read_artifact)
            old = {row['unit']:row for row in view['newly_joined']}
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
        out = encoded(dict(unit=n,reference_sha256=revision,historical_join=row,reports=proof['sources'],
                           numerical_review=numerical_ref,
                           activation_charges=charges,manifest_sha256=r['manifest_sha256']))
        dest = ROOT/'revised-receipt-readbacks'/f'unit{n}-resumed-joined-{digest(out)}.json'
        save_once(dest,out)
        assert n not in entries
        entries[n]=dict(unit=n,mode='resumed_six_checks_and_verified_unchanged_ci',task=job['id'],
            database_sha256=row['database_sha256'],events=row['events'],factor_rows=row['factor_rows'],
            proof=str(dest.relative_to(ROOT)),sha256=digest(out))
    return entries
