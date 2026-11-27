"""Check whether a unit's archival residual reproduces on its production host."""
import argparse
import gzip
import json

from prepare_direct_ci_batches import (
    CATALOG, CATALOG_SHA, ClearML, IMAGE, POOLS, RECORD, ROOT, SAMPLE, WORKERS,
    collect, digest, encoded, enqueue_on_idle_four, json_receipt, register_derived_task,
    sample_receipt, save_once, verify_result, build_programs, build_catalog,
)

FIRST = '073c0da78d5048d8ab690f404a82ee26'
FIRST_CODE = '4b0956dbc64d35c7d2f0115e766d99eb5cf3b2eb5299fe30ca8f8d9860ce63ee'
ENTRY = 'review-unit73-on-production-host.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch',action='store_true')
    parser.add_argument('--unit', type=int, default=73)
    args = parser.parse_args()
    n = args.unit
    from group_production_host_repeats import A100_REPEAT_UNITS
    if n in A100_REPEAT_UNITS:
        from join_direct_historical_receipts import historical_source
        _, review = historical_source(ClearML(), n)
        print('A100 review eligible for source join' if review else 'A100 review pending or requires further verification', n)
        return
    registration = json.loads(RECORD.read_bytes())
    jobs = registration['jobs']
    job, = [j for j in jobs if n in j['units']]
    batch = tuple(job['units'])
    first_id = job['task']
    codes, package_sha = build_programs(build_catalog())
    assert package_sha == registration['package_sha256']
    canonical = codes[jobs.index(job)]
    assert digest(canonical.encode()) == job['source_sha256']
    origin_workers = WORKERS
    placement = ROOT/f"direct-3090-{job['task']}.json"
    if placement.exists():
        alt = json.loads(placement.read_bytes())
        assert alt['parent'] == first_id and alt['units'] == job['units']
        first_id = alt['task']
        origin_workers = ('10.100.34.27-3090:gpu4,5,6,7',)
        pools = f'POOLS = {WORKERS!r}'
        assert canonical.count(pools) == 1
        canonical = canonical.replace(pools,f'POOLS = {origin_workers!r}')
        assert digest(canonical.encode()) == alt['source_sha256']
    from rolling_direct_ci import placements,validate_group
    group=placements().get(job['task'])
    if group:
        first_id=group['task']
        origin_workers=(ClearML().get_task(first_id)['last_worker'],)
    entry = f'review-unit{n}-on-production-host.py'
    c = ClearML()
    first = c.get_task(first_id)
    catalog = CATALOG.read_bytes()
    assert digest(catalog) == CATALOG_SHA
    row, = [r for r in json.loads(catalog)['units'] if r['unit'] == n]
    producer = c.get_task(row['producer'])
    host = producer['last_worker'].rsplit(':',1)[0]
    queue, = [name for name, registered in POOLS.items() if host == registered]
    assert first['last_worker'] in origin_workers and first['last_worker'].rsplit(':',1)[0] != host
    assert first['status'] in ('in_progress','completed') and first['container']['image']==IMAGE
    if group:
        assert validate_group(c,group,jobs,codes)['id']==first['id']
        base=canonical.replace(f'POOLS = {WORKERS!r}',f'POOLS = {origin_workers!r}')
    else:
        assert first['parent'] == (job['task'] if placement.exists() else registration['parent'])
        base=first['script']['diff']
        assert base==canonical
    receipt,_ = json_receipt(c,first,f'unit{n}-direct-ci-review')
    before = json.loads(gzip.decompress(receipt))
    assert before['task'] == first_id and before['worker'] == first['last_worker']
    verify_result(row,before['review'])
    old = before['review']['late_replay']
    assert before['review']['requires_roundoff_review'] and not before['review']['requires_recursive_candidate_replay']
    assert old['nonpositive_intermediates'] == 0 and old['final_states_differing_at_bit_level'] > 0
    path = ROOT/'direct-ci-registered-readbacks'/first_id/f'unit{n}-direct-ci-review.json.gz'
    assert path.read_bytes() == receipt
    prod_workers = tuple(w for w in WORKERS if w.rsplit(':',1)[0] == host)
    assert len(prod_workers) == 2
    program = base
    for original,replacement in [
        (f'UNITS = {batch!r}',f'UNITS = {(n,)!r}'),
        (f'POOLS = {origin_workers!r}',f'POOLS = {prod_workers!r}'),
        ("assert list(UNITS) in catalog['batches']",
         f"assert UNITS == {(n,)!r} and {json.dumps(list(batch),separators=(',',':'))} in catalog['batches']"),
    ]:
        assert program.count(original) == 1
        program = program.replace(original,replacement)
    compile(program,entry,'exec')
    sha = digest(program.encode())
    task = register_derived_task(c,first,f'V2V unit{n} production-host archival residual check '+sha[:12],entry,program)
    assert task['container']['image'] == IMAGE and task['script']['requirements'] == first['script']['requirements']
    record = dict(task=task['id'],source_sha256=sha,units=[n],parent=first_id,producer=producer['id'],
                  production_worker=producer['last_worker'],prior_worker=before['worker'],prior_receipt_sha256=digest(receipt))
    save_once(ROOT/f'unit{n}-production-host-task.json',encoded(record))
    from group_production_host_repeats import resolve, dispatch_repeat
    individual = task
    task = resolve(c,n,individual)
    grouped = task['id'] != individual['id']
    if task['status'] == 'created' and args.dispatch:
        print('assigned queue',dispatch_repeat(c,n,individual,queue,POOLS))
    elif task['status'] != 'created':
        result = collect(c,task,record,{n:row},json.loads(RECORD.read_bytes())['package_sha256'],
                         sample_receipt(c,c.get_task(SAMPLE)),admission_key=f'unit{n}-direct-ci-worker-admission' if grouped else 'direct-ci-worker-admission')
        if result:
            assert result == [n] and task['last_worker'] in prod_workers
            data,_ = json_receipt(c,task,f'unit{n}-direct-ci-review')
            after = json.loads(gzip.decompress(data))['review']['late_replay']
            assert all(old[k] == after[k] for k in ('late_histories','intermediate_CI_calls'))
            comparison = dict(record,worker=task['last_worker'],repeat_receipt_sha256=digest(data),
                              prior=old,repeat=after,formal_coverage_added=0)
            if grouped:
                comparison['repeat_task'] = task['id']
            save_once(ROOT/f'unit{n}-production-host-comparison.json',encoded(comparison))
    print(task['id'],task['status'])


if __name__ == '__main__':
    main()
