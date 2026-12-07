"""Build a digest-bound work plan for paired native bootstrap cohorts."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
INPUT = ROOT/'native-bootstrap-input-storage-audit.json'
ALIASES = ROOT/'native-bootstrap-identical-cohort-audit.json'
OUT = ROOT/'native-bootstrap-cohort-work-plan.json'
SEQMAP = 'AB3DMOT/scripts/KITTI/v2v4real_val_evaluate_tracking.seqmap.val'
METHODS = ('main', 'm1', 'learned-ci', 'm2', 'm3')
SEEDS = (1337, 2027, 3407)
DELAYS = (0, 100, 200)
METRICS = ('AMOTA', 'AMOTP', 'sAMOTA')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def binding(hashes, seqmap_sha):
    required = {f'{prefix}/{i:04d}.txt' for i in range(9) for prefix in (
        'AB3DMOT/results/v2v4real/rbf_vehicle/data_0', 'AB3DMOT/scripts/KITTI/v2v4real_val_label')}
    if hashes.keys() != required:
        raise ValueError('complete nine-sequence prediction and GT byte bindings required')
    return digest(json.dumps({**hashes, SEQMAP:seqmap_sha}, sort_keys=True).encode())


def plan(input_bytes, alias_bytes):
    source, equality = map(json.loads, (input_bytes, alias_bytes))
    if (equality['input_audit_sha256'] != digest(input_bytes)
            or equality['frozen_plan_sha256'] != source['plan_sha256']
            or source['draws'] != 10000
            or source['formal_draws_executed'] != 0 or equality['formal_draws_executed'] != 0):
        raise ValueError('input audit, equality audit and frozen draw plan must agree')
    if set(source['methods']) != set(METHODS):
        raise ValueError('work plan requires all five accepted methods')
    jobs = {}
    grouped = {}
    for method in METHODS:
        rows = source['methods'][method]
        expected = {(i, seed, delay) for i, (seed, delay) in
                    enumerate((s,d) for s in SEEDS for d in DELAYS)}
        actual = {(r['group'],r['seed'],r['delay_ms']) for r in rows}
        if len(rows) != 9 or actual != expected:
            raise ValueError(f'{method} must cover three seeds at all three delays')
        for row in rows:
            key = method,row['group']
            signature = binding(row['native_input_sha256'],equality['seqmap_sha256'])
            job = {k:row[k] for k in ('group','seed','delay_ms','formal_metric_receipt_sha256','conversion_sha256')}
            job.update(method=method, native_input_set_sha256=signature)
            jobs[key] = job
            grouped.setdefault(signature, []).append(key)

    reusable = {}
    for item in equality['audited_equal_pairs']:
        signature = item['native_input_set_sha256']
        method = item['method']
        audited = [(method,r['group']) for r in item['rows']]
        if (signature in reusable or sorted(audited) != sorted(grouped[signature])
                or len(audited) != 2 or {jobs[key]['delay_ms'] for key in audited} != {0,100}):
            raise ValueError('invalid or repeated input equality proof')
        for key,row in zip(audited,item['rows'],strict=True):
            job = jobs[key]
            if job['seed'] != item['seed'] or any(job[k] != row[k] for k in
                    ('delay_ms','formal_metric_receipt_sha256','conversion_sha256')):
                raise ValueError('input equality proof binds a different formal cohort')
        reusable[signature] = min(audited, key=lambda k: jobs[k]['delay_ms'])

    result = []
    for key, job in jobs.items():
        canonical = reusable.get(job['native_input_set_sha256'],key)
        result.append(dict(**job, canonical_method=canonical[0],canonical_group=canonical[1],
                           shared_draw_plan_sha256=source['plan_sha256']))
    canonical_count = sum((r['method'],r['group'])==(r['canonical_method'],r['canonical_group']) for r in result)
    if (len(result) != equality['cohorts'] or len(grouped) != equality['distinct_native_input_sets']
            or canonical_count != len(result)-len(reusable)):
        raise ValueError('cohort coverage or execution count differs from audited evidence')
    return dict(input_audit_sha256=digest(input_bytes),equality_audit_sha256=digest(alias_bytes),
        native_source=equality['native_source'],frozen_draws_plan_sha256=source['plan_sha256'],
        authoritative_inputs=len(result),canonical_executions=canonical_count,
        reused_cohorts=len(reusable),draws_per_cohort=source['draws'],
        represented_cohort_draws=len(result)*source['draws'],
        proposed_computed_cohort_draws=canonical_count*source['draws'],
        formal_draws_executed=0,jobs=result)


def include_diagnostic(work, addendum_bytes, method):
    extra = json.loads(addendum_bytes)
    if (extra.get('method','m4') != method
            or extra['prior_input_audit_sha256'] != work['input_audit_sha256']
            or extra['frozen_plan_sha256'] != work['frozen_draws_plan_sha256']
            or extra['formal_draws_executed'] != 0 or extra['cohorts'] != 9):
        raise ValueError(f'{method.upper()} addendum must bind the same audited inputs and frozen draws')
    rows = extra['rows']
    expected = [(g,seed,delay) for g,(seed,delay) in
                enumerate((s,d) for s in SEEDS for d in DELAYS)]
    if [(r['group'],r['seed'],r['delay_ms']) for r in rows] != expected:
        raise ValueError(f'incomplete or out-of-order {method.upper()} cohort inputs')
    alias = {}
    for left, right in extra['equal_0_100ms_groups']:
        if (left, right) not in ((0,1),(3,4),(6,7)) or right in alias:
            raise ValueError(f'{method.upper()} equality proof is repeated or mispaired')
        if any(rows[left][k] != rows[right][k] for k in
               ('native_input_set_sha256','native_input_sha256','native_summary_sha256')):
            raise ValueError(f'{method.upper()} reuse requires identical input and threshold-summary bytes')
        alias[right] = left
    if method == 'm4' and len(alias) != 3:
        raise ValueError(f'{method.upper()} addendum requires all three verified seed pairs')
    jobs = []
    for row in rows:
        hashes = row['native_input_sha256'].copy()
        seqmap = hashes.pop(SEQMAP)
        if binding(hashes,seqmap) != row['native_input_set_sha256']:
            raise ValueError(f'{method.upper()} input digest does not match the independently verified archive')
        group = row['group']
        jobs.append({**{k:row[k] for k in ('group','seed','delay_ms','formal_metric_receipt_sha256',
                                          'conversion_sha256','native_input_set_sha256')},
                     'method':method,'canonical_method':method,'canonical_group':alias.get(group,group),
                     'shared_draw_plan_sha256':work['frozen_draws_plan_sha256']})
    computed = len(jobs)-len(alias)
    if computed != extra['unique_native_input_sets'] or computed != len({r['native_input_set_sha256'] for r in jobs}):
        raise ValueError(f'{method.upper()} execution slots differ from the audited input sets')
    draws = work['draws_per_cohort']
    return dict(work,**{f'{method}_addendum_sha256':digest(addendum_bytes)},jobs=work['jobs']+jobs,
                authoritative_inputs=work['authoritative_inputs']+len(jobs),
                canonical_executions=work['canonical_executions']+computed,
                reused_cohorts=work['reused_cohorts']+len(alias),
                represented_cohort_draws=work['represented_cohort_draws']+len(jobs)*draws,
                proposed_computed_cohort_draws=work['proposed_computed_cohort_draws']+computed*draws)


def include_m4(work, addendum_bytes):
    return include_diagnostic(work, addendum_bytes, 'm4')


def extend_work_plan(work, m4_addendum=None, *, m0_addendum=None):
    if m4_addendum:
        work = include_m4(work, m4_addendum)
    if m0_addendum:
        work = include_diagnostic(work, m0_addendum, 'm0')
    return work


def main(output, m4_addendum=None, *, m0_addendum=None):
    result = extend_work_plan(plan(INPUT.read_bytes(), ALIASES.read_bytes()),
                              m4_addendum.read_bytes() if m4_addendum else None,
                              m0_addendum=m0_addendum.read_bytes() if m0_addendum else None)
    with NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    Path(stream.name).replace(output)
    print(output, result['canonical_executions'],flush=True)


def paired_intervals(input_bytes, alias_bytes, verified_draws, baseline='main', m4_addendum=None, *, m0_addendum=None):
    """Expand independently verified canonical draw arrays and aggregate within delay."""
    import numpy as np

    work = extend_work_plan(plan(input_bytes, alias_bytes), m4_addendum, m0_addendum=m0_addendum)
    methods = tuple(dict.fromkeys(r['method'] for r in work['jobs']))
    if baseline not in methods:
        raise ValueError('paired baseline must be in the frozen work plan')
    canonical = {(row['canonical_method'],row['canonical_group']) for row in work['jobs']}
    if set(verified_draws) != canonical:
        raise ValueError('expected exactly one verified draw array per canonical cohort')
    shape = work['draws_per_cohort'], len(METRICS)
    for array in verified_draws.values():
        if (not isinstance(array,np.ndarray) or array.shape != shape
                or array.dtype != np.float64 or not np.isfinite(array).all()):
            raise ValueError('full finite binary64 native metric draw arrays required')
    by_cohort = {(row['method'],row['group']): verified_draws[
        row['canonical_method'],row['canonical_group']] for row in work['jobs']}

    by_delay = {}
    for offset, delay in enumerate(DELAYS):
        mean_draws = {method:np.stack([by_cohort[method,group]
                      for group in range(offset,9,len(DELAYS))]).mean(axis=0)
                      for method in methods}
        intervals = {}
        for method, sample in mean_draws.items():
            means = np.quantile(sample, [.025,.975], axis=0, method='linear')
            differences = np.quantile(sample - mean_draws[baseline], [.025,.975],
                                      axis=0, method='linear')
            intervals[method] = dict(
                model_mean_draw_interval=dict(zip(METRICS,means.T.tolist(),strict=True)),
                paired_difference_interval=dict(zip(METRICS,differences.T.tolist(),strict=True)))
        by_delay[delay] = intervals
    return dict(draws_per_cohort=work['draws_per_cohort'], baseline=baseline,
                paired_unit='whole sequence', seeds=list(SEEDS),
                frozen_draws_plan_sha256=work['frozen_draws_plan_sha256'], by_delay=by_delay)


def paired_intervals_from_audits(input_bytes, alias_bytes, bound_audits, baseline='main', m4_addendum=None, *, m0_addendum=None):
    """Reopen the exact seed arrays pinned by full native draw audit receipts."""
    import numpy as np

    work = extend_work_plan(plan(input_bytes, alias_bytes), m4_addendum, m0_addendum=m0_addendum)
    canonical = {(r['native_input_set_sha256'],r['formal_metric_receipt_sha256'],r['seed']):r
                 for r in work['jobs'] if r['group'] == r['canonical_group']
                 and r['method'] == r['canonical_method']}
    verified_draws, loaded, audits = {}, {}, []
    for path, expected_sha in bound_audits:
        raw = Path(path).read_bytes()
        if digest(raw) != expected_sha:
            raise ValueError('independent audit receipt changed')
        audit = json.loads(raw)
        if (audit['kind'] != 'full_native_cluster_bootstrap_byte_and_arithmetic_audit_v1'
                or audit['full_10000_paired_draw_byte_and_arithmetic_readback'] is not True
                or audit['frozen_draws_plan_sha256'] != work['frozen_draws_plan_sha256']):
            raise ValueError('full independent readback on the frozen draw plan required')
        audits.append(expected_sha)
        for row in audit['cohort_distributions']:
            key = row['native_input_set_sha256'],row['formal_metric_receipt_sha256'],row['seed']
            if key not in canonical:
                continue
            job = canonical[key]
            cohort_key = job['method'],job['group']
            if (cohort_key in verified_draws or row['model'] != job['method']
                    or row['draw_count'] != work['draws_per_cohort']):
                raise ValueError('ambiguous or incomplete audited canonical cohort')
            array_ref = row['distribution']
            location = array_ref['path'],array_ref['sha256']
            if location not in loaded:
                array_raw = Path(location[0]).read_bytes()
                if digest(array_raw) != location[1]:
                    raise ValueError('audited native draw distribution changed')
                loaded[location] = np.load(io.BytesIO(array_raw),allow_pickle=False)
            array = loaded[location]
            index = row['seed_index']
            if (array.ndim != 3 or array.shape[0] != len(SEEDS)
                    or type(index) is not int or index != SEEDS.index(job['seed'])):
                raise ValueError('audited seed axis differs from the work plan')
            verified_draws[cohort_key] = array[index]
    result = paired_intervals(input_bytes,alias_bytes,verified_draws,baseline,m4_addendum,m0_addendum=m0_addendum)
    return dict(result, audit_receipt_sha256=audits,
                canonical_distribution_count=len(verified_draws),
                independent_per_frame_matching_reconstructed=False)


def paired_intervals_from_blocks(input_bytes, alias_bytes, draw_plan_bytes, draws, block_receipts,
                                 runtime_sha256, baseline='main', m4_addendum=None, *, m0_addendum=None):
    """Read all frozen ranges before expanding aliases and computing paired intervals."""
    from native_bootstrap_draw_shards import assemble, execution_binding

    work = extend_work_plan(plan(input_bytes, alias_bytes), m4_addendum, m0_addendum=m0_addendum)
    frozen_plan_sha = work['frozen_draws_plan_sha256']
    if digest(draw_plan_bytes) != frozen_plan_sha:
        raise ValueError('frozen native sequence-draw plan changed')
    if not isinstance(runtime_sha256, str) or len(runtime_sha256) != 64:
        raise ValueError('registered native runtime digest required')
    bytes.fromhex(runtime_sha256)
    jobs = {(row['method'], row['group']): row for row in work['jobs']
            if (row['method'], row['group']) == (row['canonical_method'], row['canonical_group'])}
    if block_receipts.keys() != jobs.keys():
        raise ValueError('complete and exact canonical cohort block coverage required')
    verified_draws = {}
    block_hashes = {}
    for cohort, job in jobs.items():
        blocks = block_receipts[cohort]
        binding = execution_binding(job, runtime_sha256)
        verified_draws[cohort] = assemble(draws, blocks, binding)
        method, group = cohort
        block_hashes.setdefault(method, {})[group] = [
            block['sha256'] for block in sorted(blocks, key=lambda item: item['first_draw'])]
    result = paired_intervals(input_bytes, alias_bytes, verified_draws, baseline, m4_addendum, m0_addendum=m0_addendum)
    return dict(result, runtime_sha256=runtime_sha256, block_sha256=block_hashes,
                canonical_distribution_count=len(verified_draws))


def verified_canonical_jobs(work, manifest):
    work_sha = digest((json.dumps(work,indent=2)+'\n').encode())
    if (manifest['work_plan_sha256'] != work_sha
            or manifest['frozen_draws_plan_sha256'] != work['frozen_draws_plan_sha256']):
        raise ValueError('formal manifest belongs to a different work plan or draw stream')
    jobs = {(row['method'],row['group']):row for row in work['jobs']
            if (row['method'], row['group']) == (row['canonical_method'],row['canonical_group'])}
    canonical = {(row['method'],row['group']):row for row in manifest['jobs']}
    if (len(canonical) != len(manifest['jobs']) or canonical.keys() != jobs.keys()
            or any(any(canonical[key][field] != value for field,value in row.items())
                   for key,row in jobs.items())):
        raise ValueError('formal manifest canonical inputs differ from the bound work plan')
    return canonical


def batch_schedule(work, manifest_bytes, draws_per_block):
    """Cover the frozen plan with parallel four-cohort batches and explicit draw ranges."""
    total = work['draws_per_cohort']
    if type(draws_per_block) is not int or not 0 < draws_per_block <= total:
        raise ValueError('draw block size must be positive and fit the frozen plan')
    manifest = json.loads(manifest_bytes)
    canonical = verified_canonical_jobs(work,manifest)
    # Keep cohorts sharing a registered archive together where possible.
    by_archive = {}
    for key,row in canonical.items():
        by_archive.setdefault(row['archive']['sha256'],[]).append(key)
    ordered = [key for keys in by_archive.values() for key in keys]
    if len(ordered) < 2:
        raise ValueError('a batch schedule requires at least two canonical cohorts')
    batches = [ordered[i:i+4] for i in range(0,len(ordered),4)]
    if len(batches[-1]) == 1:
        batches[-1].insert(0,batches[-2].pop())
    ranges = [[first,min(total,first+draws_per_block)] for first in range(0,total,draws_per_block)]
    return dict(manifest_sha256=digest(manifest_bytes),draws_per_cohort=total,
                canonical_cohorts=len(ordered),draws_per_block=draws_per_block,
                batches=[[dict(method=method,group=group,ranges=ranges) for method,group in batch]
                         for batch in batches])


def formal_paired_intervals_from_blocks(input_bytes, alias_bytes, draw_plan_bytes, draws, block_receipts,
                                        manifest_record, admission_records, baseline='main',
                                        m4_addendum=None, *, m0_addendum=None):
    """Publish paired intervals only from admitted canonical block receipts."""
    from run_native_cluster_bootstrap import read_bound, resource_receipt_binding
    from native_bootstrap_draw_shards import execution_binding

    work = extend_work_plan(plan(input_bytes, alias_bytes), m4_addendum, m0_addendum=m0_addendum)
    manifest = read_bound(manifest_record)
    jobs = verified_canonical_jobs(work,manifest)
    if block_receipts.keys() != jobs.keys():
        raise ValueError('formal block receipts must cover every canonical cohort')
    admissions = {record['sha256']:resource_receipt_binding(record,manifest_record['sha256'])
                  for record in admission_records}
    if not admissions:
        raise ValueError('formal aggregation requires a verified execution admission')
    runtime = manifest['native_runtime']['sha256']
    used = set()
    for cohort, blocks in block_receipts.items():
        binding = execution_binding(jobs[cohort], runtime)
        for block in blocks:
            receipt = block.get('formal_resource_binding') or {}
            pin = receipt.get('admission_sha256')
            if pin not in admissions or receipt != admissions[pin] or block.get('execution_binding') != binding:
                raise ValueError(f'unadmitted or misbound native block for {cohort}')
            used.add(pin)
    result = paired_intervals_from_blocks(input_bytes, alias_bytes, draw_plan_bytes, draws, block_receipts,
                                          runtime, baseline, m4_addendum, m0_addendum=m0_addendum)
    return dict(result, formal_manifest_sha256=manifest_record['sha256'],
                resource_admission_sha256=sorted(used))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--m4-input-addendum',type=Path)
    parser.add_argument('--m0-input-addendum',type=Path)
    parser.add_argument('--batch-manifest',type=Path)
    parser.add_argument('--draws-per-block',type=int)
    options = parser.parse_args()
    if (options.m4_input_addendum or options.m0_input_addendum) and options.output == OUT:
        parser.error('--output is required with a diagnostic addendum')
    if bool(options.batch_manifest) != (options.draws_per_block is not None):
        parser.error('--batch-manifest and --draws-per-block must be provided together')
    if options.batch_manifest:
        if options.output == OUT:
            parser.error('--output is required for a batch schedule')
        work = extend_work_plan(plan(INPUT.read_bytes(),ALIASES.read_bytes()),
                                options.m4_input_addendum.read_bytes() if options.m4_input_addendum else None,
                                m0_addendum=options.m0_input_addendum.read_bytes() if options.m0_input_addendum else None)
        schedule = batch_schedule(work,options.batch_manifest.read_bytes(),options.draws_per_block)
        with options.output.open('x') as stream:
            json.dump(schedule,stream,indent=2)
            stream.write('\n')
        print(f"{len(schedule['batches'])} batches cover {schedule['canonical_cohorts']} canonical cohorts")
    else:
        main(options.output,options.m4_input_addendum,m0_addendum=options.m0_input_addendum)
