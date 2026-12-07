"""Independently read per-sequence auxiliary metrics and compare paired sequences."""
import argparse
import hashlib
import json
import math
from statistics import mean, stdev

from audit_native_identity_baselines import CONFIGS
from prepare_native_rbf_ablation_inputs import NATIVE_METHODS as ABLATIONS
from collect_native_clearml import CoverageReader, metadata_for
from dispatch_pair_trackeval import ROOT, inputs_for, main_readback_paths
from read_native_metric_receipt import digest

IDENTITY_METHODS = (*CONFIGS,*ABLATIONS)

FIELDS = ('HOTA', 'AssA', 'DetA', 'IDF1')
PROTOCOL = 'auxiliary_BEV_IoU_HOTA_0.05_to_0.95_Identity_0.5'


def read(client, task, key):
    meta = metadata_for(task,key)
    raw = client.read_artifact(meta)
    assert len(raw) == meta['content_size'] and hashlib.sha256(raw).hexdigest() == meta['hash']
    return json.loads(raw), raw


def collect(method):
    prefix = method.lower()
    register = ROOT/f'{prefix}-trackeval-dispatch.json'
    if not register.exists():
        return {}
    import numpy as np
    from tools.event_track_v2x.stage1_sequence_statistics import aggregate, metric_values, sufficient

    client = CoverageReader()
    main = main_readback_paths() if method=='main' else {}
    accepted = {}
    folder = ROOT/f'{prefix}-trackeval-readbacks'
    folder.mkdir(exist_ok=True)
    for job in json.loads(register.read_bytes()):
        task = client._api('tasks.get_by_id',{'task':job['task']})['task']
        keys = {a['key'] for a in task.get('execution',{}).get('artifacts',[])}
        if 'adapter-validation' not in keys:
            continue
        control, raw = read(client,task,'adapter-validation')
        assert set(control['golden_cases']) == {'perfect','identity_switch','empty'}
        assert all(control[k] is True for k in ('geometry_scalar_parity','empty_frames_retained','duplicate_id_rejected'))
        if 'offline_wheelhouse_sha256' in job:
            assert control['offline_wheelhouse_sha256'] == job['offline_wheelhouse_sha256']
            assert control['offline_dependency_lock_sha256'] == job['offline_dependency_lock_sha256']
        (folder/f'{task["id"]}-adapter-validation.json').write_bytes(raw)
        inputs = inputs_for(client,method,job['groups'])
        for g in job['groups']:
            key = f'trackeval-{g}'
            if key not in keys:
                continue
            spec = inputs[g]
            row, raw = read(client,task,key)
            assert row['group'] == g and row['method'] == method and row['protocol'] == PROTOCOL
            assert row['frames'] == 1993 and set(row['per_sequence']) == set(spec['frames'])
            assert row['runtime'] == dict(numpy='1.26.4',shapely='2.0.7')
            if method=='main':
                assert row['prior_trackeval_receipt_sha256']==spec['receipt_sha256']
                prior = json.loads(main[g].read_bytes())
                assert row['input']==prior['input']==spec['input']
                assert row['metrics']==prior['metrics'] and row['per_sequence']==prior['per_sequence']
            else:
                assert row['formal_receipt_sha256'] == spec['receipt_sha256']
            assert row['native_archive_sha256'] == spec['archive']['sha256']
            assert row['input']['frames'] == spec['frames']
            assert all(row['input']['files'][f'gt/{seq}.txt'] == sha for seq,sha in spec['gt'].items())
            for values in (row['metrics'],*row['per_sequence'].values()):
                assert set(values) == set(FIELDS) and all(math.isfinite(v) and 0 <= v <= 1 for v in values.values())
            order = sorted(spec['frames'])
            stats = sufficient(row['sufficient_by_sequence'],order)
            assert np.allclose(metric_values(aggregate(stats,np.ones((1,len(order)))))[0],
                               [row['metrics'][key] for key in FIELDS],rtol=0,atol=1e-12)
            path = folder/f'trackeval-{g}.json'
            pending = path.with_suffix('.partial')
            pending.write_bytes(raw)
            pending.replace(path)
            accepted[g] = path
    print(f'{method} auxiliary independent readback {len(accepted)}/9',flush=True)
    return accepted


def paired_summary(method, accepted):
    if set(accepted) != set(range(9)):
        return
    import numpy as np

    main = main_readback_paths()
    rows = {g: (json.loads(main[g].read_bytes()),json.loads(accepted[g].read_bytes())) for g in range(9)}
    sequences = sorted(rows[0][0]['per_sequence'])
    assert len(sequences) == 9
    for base, peer in rows.values():
        assert base['protocol'] == peer['protocol'] == PROTOCOL and base['frames'] == peer['frames'] == 1993
        assert sorted(peer['per_sequence']) == sorted(base['per_sequence']) == sequences
        for seq in sequences:
            assert base['input']['files'][f'gt/{seq}.txt'] == peer['input']['files'][f'gt/{seq}.txt']
    rng = np.random.Generator(np.random.PCG64(1337))
    samples = rng.integers(len(sequences),size=(10000,len(sequences)),dtype=np.int64)
    delays = {}
    for offset,delay in enumerate((0,100,200)):
        effects = np.array([[[peer['per_sequence'][seq][key]-base['per_sequence'][seq][key]
                             for key in FIELDS] for seq in sequences]
                            for base,peer in (rows[g] for g in range(offset,9,3))])
        # Keep each sequence's three seed pairs together in every resample.
        means = effects.mean(axis=0)
        lower,upper = np.quantile(means[samples].mean(axis=1),(.025,.975),axis=0)
        delays[delay] = {key:dict(mean=float(avg),lower95=float(lo),upper95=float(hi))
                         for key,avg,lo,hi in zip(FIELDS,means.mean(axis=0),lower,upper)}
    evidence = dict(method=method, paired_estimand='method_minus_main_equal_sequence_and_seed_mean',
                    protocol=PROTOCOL, seeds=[1337,2027,3407], sequences=sequences, rng='PCG64',
                    bootstrap_seed=1337, draws=10000, by_delay=delays,
                    main_receipts={g:digest(p) for g,p in main.items()},
                    method_receipts={g:digest(p) for g,p in accepted.items()})
    path = ROOT/f'{method.lower()}-trackeval-paired-bootstrap.json'
    path.write_text(json.dumps(evidence,indent=2)+'\n')
    print(path,flush=True)


def pooled_summary(method, accepted, main, *, reference_method='main'):
    if set(main)!=set(range(9)) or set(accepted)!=set(range(9)):
        return
    import numpy as np
    from tools.event_track_v2x.stage1_sequence_statistics import aggregate,draws,metric_values,sufficient

    pairs = [(json.loads(main[g].read_bytes()),json.loads(accepted[g].read_bytes())) for g in range(9)]
    order = sorted(pairs[0][0]['per_sequence'])
    assert len(order)==9
    _, weights = draws(len(order))
    full = np.ones((1,len(order)),dtype=np.int64)
    effects, overall = [],[]
    for base,peer in pairs:
        assert base['protocol']==peer['protocol']==PROTOCOL and base['frames']==peer['frames']==1993
        assert sorted(base['per_sequence'])==sorted(peer['per_sequence'])==order
        assert all(base['input']['files'][f'gt/{s}.txt']==peer['input']['files'][f'gt/{s}.txt'] for s in order)
        a,b = (sufficient(r['sufficient_by_sequence'],order) for r in (base,peer))
        effects.append(metric_values(aggregate(b,weights))-metric_values(aggregate(a,weights)))
        overall.append((metric_values(aggregate(b,full))-metric_values(aggregate(a,full)))[0])
    grouped = {}
    for offset,delay in enumerate((0,100,200)):
        samples = np.mean(effects[offset::3],axis=0)
        point = np.mean(overall[offset::3],axis=0)
        lower,upper = np.quantile(samples,(.025,.975),axis=0)
        grouped[delay] = {key:dict(effect=float(value),lower95=float(lo),upper95=float(hi))
                          for key,value,lo,hi in zip(FIELDS,point,lower,upper)}
    result = dict(method=method,protocol=PROTOCOL,
                  estimand=f'method-minus-{reference_method} pooled metric averaged across seed pairs',
                  seeds=[1337,2027,3407],sequences=order,bootstrap_seed=1337,draws=10000,rng='PCG64',
                  by_delay=grouped)
    if reference_method=='main':
        result['main_receipts'] = {g:digest(p) for g,p in main.items()}
        path = ROOT/f'{method.lower()}-trackeval-pooled-bootstrap.json'
    else:
        result.update(reference_method=reference_method,reference_receipts={g:digest(p) for g,p in main.items()})
        path = ROOT/f'{method.lower()}-vs-{reference_method}-trackeval-pooled-bootstrap.json'
    result['method_receipts'] = {g:digest(p) for g,p in accepted.items()}
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(path,flush=True)
    return path


def combine():
    """Summarize completed, hash-bound auxiliary comparisons for the paper."""
    methods = ('m1', 'learned-ci', 'geometry', 'm0', 'm2', 'm3', 'm4', *IDENTITY_METHODS)
    labels = {'main': 'Recover Before Fuse', 'learned-ci': 'learned+CI',
              'geometry': '几何基线'}
    groups = set(range(9))
    by_delay = {delay: {} for delay in (0, 100, 200)}
    sources = {}

    def checked_metrics(method, pins):
        assert set(map(int, pins)) == groups
        records = {}
        for group in sorted(groups):
            path = ROOT/f'{method}-trackeval-readbacks'/f'trackeval-{group}.json'
            assert digest(path) == pins[str(group)]
            row = json.loads(path.read_bytes())
            assert row['group'] == group and row['method'].lower() == method
            assert row['protocol'] == PROTOCOL and row['frames'] == 1993
            assert set(row['metrics']) == set(FIELDS) and len(row['per_sequence']) == 9
            records[group] = row['metrics']
        return records

    for method in methods:
        path = ROOT/f'{method}-trackeval-pooled-bootstrap.json'
        if not path.exists():
            continue
        proof = json.loads(path.read_bytes())
        assert proof['method'].lower() == method and proof['protocol'] == PROTOCOL
        assert proof['seeds'] == [1337, 2027, 3407] and proof['draws'] == 10000
        refs = checked_metrics('main', proof['main_receipts'])
        results = checked_metrics(method, proof['method_receipts'])
        for offset, (delay, rows) in enumerate(by_delay.items()):
            cohorts = range(offset, 9, 3)
            for name, metrics in (('main', refs), (method, results)):
                stats = {}
                for field in FIELDS:
                    values = [metrics[g][field] for g in cohorts]
                    stats[field] = dict(mean=mean(values), sample_sd=stdev(values))
                assert rows.setdefault(name, stats) == stats
            for field in FIELDS:
                effect = rows[method][field]['mean'] - rows['main'][field]['mean']
                assert math.isclose(effect, proof['by_delay'][str(delay)][field]['effect'],
                                    rel_tol=0, abs_tol=1e-12)
        sources[method] = digest(path)
    if not sources:
        return

    lines = ['# V2V 官方 test 辅助跟踪指标对照', '',
             '各组覆盖官方 test 九条序列、1,993 帧，采用相同的 vehicle GT。'
             'HOTA、AssA 和 DetA 使用 BEV IoU 0.05–0.95，IDF1 使用 0.5。'
             '表中为三个种子的均值与样本标准差。', '',
             '| 延迟（ms） | 方法 | HOTA | AssA | DetA | IDF1 |',
             '|---:|---|---:|---:|---:|---:|']
    for delay, methods_at_delay in by_delay.items():
        for method, stats in methods_at_delay.items():
            cells = ' | '.join(f'{stats[k]["mean"]:.8f} ± {stats[k]["sample_sd"]:.8f}' for k in FIELDS)
            lines.append(f'| {delay} | {labels.get(method, method.upper())} | {cells} |')
    lines += ['', '## 配对序列重采样', '',
              '每次按序列重采样并保留三个种子配对，从计数重算合并指标。'
              '各回执包含 10,000 次重采样得到的差值及 95% 百分位区间。', '']
    for method in sources:
        lines.append(f'- [{labels.get(method, method.upper())} 配对比较]({method}-trackeval-pooled-bootstrap.json)')
    evidence = ROOT/'native-methods-trackeval-comparison.json'
    report = ROOT/'native-methods-trackeval-comparison.md'
    evidence.write_text(json.dumps(dict(protocol=PROTOCOL, pooled_bootstrap_sha256=sources,
                                        three_seed_summary=by_delay), indent=2)+'\n')
    report.write_text('\n'.join(lines)+'\n')
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=('main','M0','M1','M2','M3','M4','learned-ci','geometry',*IDENTITY_METHODS,'combined'))
    args = parser.parse_args()
    if args.method == 'combined':
        combine()
    else:
        accepted = collect(args.method)
        if args.method != 'main':
            paired_summary(args.method, accepted)
            pooled_summary(args.method, accepted, collect('main'))
            combine()
