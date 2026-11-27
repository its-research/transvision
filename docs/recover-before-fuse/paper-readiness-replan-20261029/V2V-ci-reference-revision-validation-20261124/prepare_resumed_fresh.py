"""Bind the resumed final-archive readback and unchanged-CI proof for the last numerical check."""
import argparse
import json

from collect_revised_unit_receipts import FLAGS, fetch
from join_direct_historical_receipts import historical_source
from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_historical_semantics import build_fresh
from prepare_resumed_archive_readbacks import UNITS, registration_path
from start_revised_raw_factors import POOLS
from start_revised_structure_causal import PARENT, replace_once


def build(source, row, archive, original, review_ref):
    with_owner = dict(row['archive'],task=row['producer'])
    assert original['archive']==with_owner and original['producer']==row['producer'] and original['unit']==row['unit']
    assert original['all_event_ids_and_serialized_outputs_verified'] is True
    assert all(original['database'][k]==v for k,v in row['database'].items())
    augmented = dict(original,archive=row['archive'],original_readback=archive,numerical_review=review_ref,
                     prior_ci_review_sha256=review_ref['sha256'],prior_ci_review_task=review_ref['task'])
    pin = digest(encoded(augmented))
    src = build_fresh(source,dict(row,archive=with_owner),archive['task'],archive,review_ref['sha256'])
    verify = """                ci_ref=CI_REF
                ci_path=d/'registered-ci-review.json'
                pull(Task.get_task(task_id=ci_ref['task']),ci_ref['key'],ci_path,ci_ref)
                ci=json.loads(ci_path.read_bytes())
                assert ci['unit']==n and ci['task']==ci_ref['task'] and ci['archive']==r['archive']
                assert ci['database_sha256']==sha(db) and ci['inputs']['events']==r['events'] and ci['inputs']['rows']==r['factor_rows']
                assert ci['requires_roundoff_review'] is False and ci['requires_recursive_replay'] is False
                bound=dict(r,archive={k:v for k,v in r['archive'].items() if k!='task'},original_readback=ARC_REF,
                           numerical_review=ci_ref,prior_ci_review_sha256=ci_ref['sha256'],prior_ci_review_task=ci_ref['task'])
                q=d/'reviewed-archive-readback.json'
                q.write_text(json.dumps(bound,indent=2,sort_keys=True)+'\\n')
                assert sha(q)==BOUND_SHA
                assert task.upload_artifact('unit%d-independent-archive-readback'%n,q,wait_on_upload=True)
"""
    verify=verify.replace('CI_REF',repr(review_ref)).replace('ARC_REF',repr(archive)).replace('BOUND_SHA',repr(pin))
    src=replace_once(src,"                assert sha(db)==p['sha256']\n                with closing",
                     "                assert sha(db)==p['sha256']\n"+verify+"                with closing")
    compile(src,'resumed_fresh.py','exec')
    return src,dict(key=f"unit{row['unit']}-independent-archive-readback",bytes=len(encoded(augmented)),sha256=pin)


def prepare(client, n, dispatch):
    row,review = historical_source(client,n)
    if review is None:
        print(n,'awaiting unchanged resumed CI review')
        return
    registrations = {}
    for kind in ('final-archive-readback','raw-factors','semantic'):
        reg=json.loads(registration_path(kind).read_bytes())
        assert reg['units']==list(UNITS)
        task=client.get_task(reg['task'])
        assert digest(task['script']['diff'].encode())==reg['source_sha256']
        if task['status']!='completed':
            print(n,'awaiting',kind,task['status'])
            return
        registrations[kind]=task
    arc,raw,sem=registrations.values()
    directory=ROOT/'revised-receipt-readbacks'
    original,archive=fetch(client,arc,f'unit{n}-independent-archive-readback',directory)
    _,job,review_sha=review
    check,ci_ref=fetch(client,job,f'unit{n}-resumed-ci-review',directory)
    assert ci_ref['sha256']==review_sha and check==review[0]
    case=row['case']
    assert original['events']==case['events'] and original['factor_rows']==case['expected_original_factor_rows']
    source_pin=None
    for kind in ('raw','factors','structure','causal','conditional_action_search'):
        t=raw if kind in ('raw','factors') else sem
        doc,pin=fetch(client,t,f'unit{n}-independent-{kind}',directory)
        result=doc.get('result',doc)
        assert all(result[k] is True for k in FLAGS[kind])
        binding=doc.get('binding',result)
        assert binding['database_sha256']==row['database']['sha256']
        if 'database_sha256' in result:
            assert result['database_sha256']==row['database']['sha256']
        if kind=='raw':
            source_pin=pin
            assert result['events']==case['events']
        if kind in ('raw','factors'):
            assert result['rows']==case['expected_original_factor_rows']
            assert all(result[k]==case[k] for k in ('seed','sequence_id','delay_us'))
        if kind=='factors':
            assert result['raw_report_sha256']==source_pin['sha256'] and result['checkpoint_sha256']==case['checkpoint_sha256']
            assert result['atol']==result['rtol']==1e-4
    parent=client.get_task(PARENT)
    src,ref=build(parent['script']['diff'],row,archive,original,ci_ref)
    sha=digest(src.encode())
    task=register_derived_task(client,parent,f'V2V resumed unit{n} four-process fresh state '+sha[:14],'resumed_fresh.py',src)
    if n == 62 and (ROOT/'unit62-eight-rank-replacement.json').exists():
        replacement = json.loads((ROOT/'unit62-eight-rank-replacement.json').read_bytes())
        assert replacement['prior'] == task['id'] and replacement['workers'] == 8
        task = client.get_task(replacement['task'])
        assert task['parent'] == replacement['prior']
        assert digest(task['script']['diff'].encode()) == replacement['source_sha256']
    binding=dict(unit=n,raw_task=raw['id'],review_sha256=review_sha,readback=dict(ref,task=task['id']))
    for label,producer in [('semantic',sem),('fresh-state',task)]:
        save_once(ROOT/f'historical-unit{n}-{label}-task.json',encoded(dict(binding,task=producer['id'],
                                                source_sha256=digest(producer['script']['diff'].encode()))))
    print(n,task['id'],task['status'])
    if dispatch and task['status']=='created':
        print('queue',enqueue_on_idle_four(client,task['id'],pool_hosts=POOLS))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--unit',type=int,choices=UNITS,required=True)
    ap.add_argument('--dispatch',action='store_true')
    args=ap.parse_args()
    prepare(ClearML(),args.unit,args.dispatch)
