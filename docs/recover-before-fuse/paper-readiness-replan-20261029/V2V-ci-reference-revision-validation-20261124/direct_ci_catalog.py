"""Bind every still-unassigned direct-production control to its original case, seal and archive."""
from functools import lru_cache
import json

from prepare_control_census import BINDINGS_SHA, ROOT, digest, encoded, metadata_for
from verify_resumed_runtime_sources import PLAN, ROUTES, pinned

READBACKS = ROOT.parent/'V2V-clearml-readbacks-20261124'/'historical-source-recovery'
SEALED = '5bc746f7ebef30b6af3164f731d8bbacb00709b038afc7fb8723000e39181143'
ORIGINAL_INPUTS = 'bac0ed719fec99a59a410373dc081d55a9c2d438639a0591dd4b475bfc1e2d87'
CURRENT = '066193122b76f343a3a82a373accd184789e2fd84c7dba2560c0b6a80b7178e8'
HISTORICAL_RESUMES = '5c5e484f3b494db7197bc7d5fb1cabb843d98dc6ad4b98c7b4ab7fa27b887fab'
CATALOG = ROOT/'direct-ci-catalog.json'


def build():
    plan = pinned(ROOT/'validation-plan.json', PLAN)
    orig = pinned(ROOT/'all81-original-input-readback.json', ORIGINAL_INPUTS)['units']
    producers = pinned(ROOT/'historical-66-production-ci-routes.json', ROUTES)
    bindings = pinned(ROOT/'historical-runtime-source-bindings.json', BINDINGS_SHA)
    entries = pinned(READBACKS/'verified-historical-source-bindings.json', SEALED)
    early = pinned(READBACKS/'units0-4-historical-source-bindings.json', producers['original_units0_to4_evidence_sha256'])['units']
    sealed = {r['unit']:r for r in entries['units_with_metadata_and_seal_bindings']}
    direct = set(producers['covered_historical_unit_ids'])
    assert set(sealed) == direct and len(direct) == 66
    same = set(bindings['same_sequence_historical_controls'])
    assert same == set(plan['same_sequence_units'])-{34,43}
    recent = {r['unit'] for r in pinned(ROOT/'current-ten-ci-resume-readback.json', CURRENT)['units']}
    resumed = {r['unit'] for r in pinned(ROOT/'historical-resumed-ci-routes.json', HISTORICAL_RESUMES)['units']}
    subset = direct-same
    sets = [subset,same,recent,resumed,{34,43}]
    assert [len(s) for s in sets] == [59,7,10,3,2] and set.union(*sets) == set(range(81))
    assert sum(map(len,sets))==81
    previously_bound = {r['unit']:r for r in bindings['source_bound_units']}
    rows = []
    for u in sorted(subset):
        case = plan['units'][u]
        s = sealed[u]
        tid = s['archive']['task']
        source = producers['production_entry_points'][tid]
        assert u in source['selected_units'] and s['seal']['task'] == tid
        receipt = source['historical_outputs'][str(u)]
        archive = s['archive']['artifact']
        ref = dict(key=archive['key'],bytes=archive['content_size'],sha256=archive['hash'])
        assert receipt['registered_archive_sha256']==ref['sha256'] and case['unit']==u
        assert all(orig[str(u)][k]==case[k] for k in ('seed','sequence_id','delay_us','events'))
        assert orig[str(u)]['expected_factor_rows_from_cache_manifest']==case['expected_original_factor_rows']
        if u in previously_bound:
            old = previously_bound[u]
            assert old['task']==tid and old['archive']==ref and old['registered_db']==s['database']
            assert old['actual_manifest']['sha256']==source['runtime_manifest_sha256']
            assert old['seal_sha256']==s['seal']['sha256']
        else:
            old, = [r for r in early if r['unit']==u]
            assert old['producer']==tid and old['database_sha256']==s['database']['sha256']
            assert old['events']==case['events'] and old['factor_rows']==case['expected_original_factor_rows']
        result_key = 'complete-unit-result' if source['original_class']=='single' else 'parallel-replay-registered-results'
        rows.append(dict(unit=u,case=case,producer=tid,archive=ref,database=s['database'],
                         seal={k:s['seal'][k] for k in ('key','bytes','sha256')},
                         production_receipt=dict(key=result_key,sha256=receipt['unit_production_receipt_sha256']),
                         production_manifest_sha256=source['runtime_manifest_sha256']))
    # Similar workloads finish together, making the full allocation available for the next queue entry.
    work = sorted(rows,key=lambda r:(r['case']['expected_original_factor_rows'],r['case']['events'],r['unit']))
    batches = [[r['unit'] for r in work[i:i+4]] for i in range(0,len(work),4)]
    assert len(batches)==15 and all(1<=len(b)<=4 for b in batches)
    return dict(units=rows,batches=batches,scope='Direct productions outside the seven same-sequence historical controls',
                original_schedule_sha256=ORIGINAL_INPUTS,production_routes_sha256=ROUTES,archived_seals_sha256=SEALED,
                plan_sha256=PLAN,registered_runtime_bindings_sha256=BINDINGS_SHA,all81_groups=[sorted(s) for s in sets],
                events=sum(r['case']['events'] for r in rows),factor_rows=sum(r['case']['expected_original_factor_rows'] for r in rows),
                formal_acceptance=False)


def check_live(client, catalog):
    ids = sorted({r['producer'] for r in catalog['units']})
    tasks = {t['id']:t for t in client._api('tasks.get_all',{'id':ids,'page_size':200,
             'only_fields':['id','project','execution.artifacts']})['tasks']}
    assert set(tasks)==set(ids) and len({t['project'] for t in tasks.values()})==1

    @lru_cache(None)
    def receipt(tid,key):
        art = metadata_for(tasks[tid],key)
        raw = client.read_artifact(art)
        assert digest(raw)==art['hash'] and len(raw)==art['content_size']
        return json.loads(raw),dict(key=key,sha256=art['hash'],bytes=art['content_size'])

    for row in catalog['units']:
        u,tid,case = row['unit'],row['producer'],row['case']
        pin = row['archive']
        art = metadata_for(tasks[tid],pin['key'])
        assert (art['content_size'],art['hash'])==(pin['bytes'],pin['sha256'])
        seal, verified = receipt(tid,row['seal']['key'])
        assert verified==row['seal'] and seal['files']['sequence-0.sqlite']==row['database']
        assert seal['transport_and_event_coverage_passed'] and all(seal[k]==case[k] for k in ('seed','delay_us','sequence_id','events'))
        key = row['production_receipt']['key']
        body, verified = receipt(tid,key)
        assert verified['sha256']==row['production_receipt']['sha256']
        if key=='complete-unit-result':
            assert body['unit_index']==u and body['archive_remote_readback'] and body['transport_and_event_coverage_passed']
            assert (body['archive_sha256'],body['archive_bytes'])==(pin['sha256'],pin['bytes'])
        else:
            slot = body[str(u)]
            assert slot['exit_code']==slot['seal_exit_code']==0 and slot['seal_sha256']==row['seal']['sha256']
            assert slot['artifacts']['archive']==dict(name=pin['key'],bytes=pin['bytes'],sha256=pin['sha256'])
    return next(iter(tasks.values()))['project']

