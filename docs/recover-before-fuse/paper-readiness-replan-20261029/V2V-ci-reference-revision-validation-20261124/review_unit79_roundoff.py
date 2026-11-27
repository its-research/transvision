"""Repeat the unit 79 same-sequence control on its production host."""
import argparse
import json

from prepare_same_sequence_ci_controls import (
    ROOT, SAMPLE, ClearML, UNITS, assignments, collect, controls, digest, encoded,
    enqueue_on_idle_four, extend_pools, json_receipt, register_derived_task, sample_receipt,
    save_once, source,
)
from prepare_control_census import ELIGIBLE_POOLS
from start_revised_structure_causal import replace_once

RECORD = ROOT / 'unit79-production-host-task.json'
HOST = ELIGIBLE_POOLS['GPU4-5090']


def repeat_spec(client, first, row, prior_sha):
    base, _ = source()
    base = extend_pools(base, '10.100.34.27-3090:gpu4,5,6,7')
    placement = json.loads((ROOT/'same-sequence-3090-placement.json').read_bytes())
    assert first['id'] == placement['task'] and first['parent'] == placement['parent']
    assert first['status'] == 'completed' and first['script']['diff'] == base
    assert digest(base.encode()) == placement['source_sha256']
    producer = client.get_task(row['task'])
    assert producer['last_worker'].rsplit(':',1)[0] == HOST
    pools = assignments(base, {'POOLS'})['POOLS']
    allowed = tuple(w for w in pools if w.rsplit(':',1)[0] == HOST)
    assert len(allowed) == 2
    src = replace_once(base, 'POOLS = '+repr(pools), 'POOLS = '+repr(allowed))
    src = replace_once(src, 'UNITS = '+repr(UNITS), 'UNITS = (79,)')
    src = replace_once(src, ' - {52}) == list(UNITS)', ' - {52}) == '+repr(list(UNITS))+' and UNITS == (79,)')
    compile(src,'review_unit79.py','exec')
    return src, dict(parent=first['id'], producer=producer['id'], units=[79],
                     production_worker=producer['last_worker'], prior_receipt_sha256=prior_sha,
                     source_sha256=digest(src.encode()))


def verified_repeat(client, first, row, pack, prior, prior_sha):
    rec = json.loads(RECORD.read_bytes())
    from group_production_host_repeats import resolve
    individual = client.get_task(rec['task'])
    repeat = resolve(client,79,individual)
    if repeat['status'] != 'completed':
        return None
    src, fields = repeat_spec(client, first, row, prior_sha)
    assert rec == dict(fields,task=individual['id']) and individual['parent'] == first['id']
    assert individual['script']['diff'] == src and repeat['container']['image'] == first['container']['image']
    assert repeat['last_worker'] in assignments(src,{'POOLS'})['POOLS']
    out = ROOT/'unit79-production-host-repeat'
    out.mkdir(exist_ok=True)
    sample_sha = sample_receipt(client,client.get_task(SAMPLE))
    collect(client,repeat,{79:row},pack,sample_sha,directory=out)
    raw,meta = json_receipt(client,repeat,'unit79-ci-late-history-readback')
    proof = json.loads(raw)
    for k in ('database','producer','archive','package_sha256','sample_sha256'):
        assert proof[k] == prior[k]
    before,after = prior['evidence'],proof['evidence']
    for k in ('intermediate_CI_calls','late_histories','runtime_manifest_sha256'):
        assert before[k] == after[k]
    assert before['nonpositive_intermediates'] == 0 and before['final_states_differing_at_bit_level'] > 0
    save_once(out/'comparison.json',encoded(dict(prior_sha256=prior_sha,repeat_sha256=meta['hash'],prior=before,repeat=after)))
    if after['nonpositive_intermediates'] or after['final_states_differing_at_bit_level']:
        return None
    return repeat,meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch',action='store_true')
    args = parser.parse_args()
    c = ClearML()
    row = controls()[79]
    first = c.get_task(json.loads((ROOT/'same-sequence-3090-placement.json').read_bytes())['task'])
    _,pack = source()
    sample = sample_receipt(c,c.get_task(SAMPLE))
    collect(c,first,controls(),pack,sample)
    raw,meta = json_receipt(c,first,'unit79-ci-late-history-readback')
    prior = json.loads(raw)
    assert prior['worker'] == first['last_worker'] and prior['evidence']['nonpositive_intermediates'] == 0
    assert prior['evidence']['final_states_differing_at_bit_level'] > 0
    src,fields = repeat_spec(c,first,row,meta['hash'])
    job = register_derived_task(c,first,'V2V unit79 production-host archival residual check '+fields['source_sha256'][:12],'review_unit79.py',src)
    save_once(RECORD,encoded(dict(fields,task=job['id'])))
    from group_production_host_repeats import resolve, dispatch_repeat
    individual = job
    job = resolve(c,79,individual)
    print(job['id'],job['status'])
    if args.dispatch and job['status']=='created':
        print('queue',dispatch_repeat(c,79,individual,'GPU4-5090',ELIGIBLE_POOLS))
    if job['status']=='completed':
        print('bit-exact repeat',bool(verified_repeat(c,first,row,pack,prior,meta['hash'])))
