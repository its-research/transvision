"""Compute within-method latency contrasts from accepted V2V receipts."""
import json
import math
from statistics import mean, stdev

from audit_native_baseline_inputs import COMPOSITION, original_path
from collect_pair_trackeval import FIELDS as AUX_FIELDS, PROTOCOL
from join_native_m1_metrics import DELAYS, FIELDS, OUT, ROOT, SEEDS, TITLES, verify_metrics
from read_native_metric_receipt import digest

KNOWN_IDENTICAL = ('m1','learned-ci','m2')
SOURCE = ROOT/'v2v-delay-source-comparison.json'
OUTPUT = ROOT/'native-delay-effect-comparison.json'
THRESHOLD_PARITY = ROOT/'native-delay-threshold-parity.json'


def main_trackeval_receipts():
    # Existing comparison receipts independently pin the same main readbacks.
    by_group = {}
    for method in KNOWN_IDENTICAL:
        document = json.loads((ROOT/f'{method}-trackeval-pooled-bootstrap.json').read_bytes())
        pins = document['main_receipts']
        if by_group:
            assert by_group==pins
        by_group = pins
    return by_group


def check_schedules(schedules, counts):
    vehicle, road = 'vehicle-side','infrastructure-side'
    payload = lambda row: {key:value for key,value in row.items() if key!='arrival_us'}
    prior = {}
    openings = paired = equal = 0
    for now, deadline, lag in zip(*schedules,strict=True):
        header = lambda event: {key:value for key,value in event.items() if key!='deliveries'}
        assert header(now)==header(deadline)==header(lag)
        sequence = now['sequence_id']
        sources = [{row['side']:row for row in event['deliveries']} for event in (now,deadline,lag)]
        current, waited, delayed = sources
        assert len(current)==len(waited)==2 and set(current)==set(waited)=={vehicle,road}
        assert all(payload(current[side])==payload(waited[side]) for side in current)
        assert current[road]['arrival_us']==now['reference_us']
        assert waited[road]['arrival_us']==now['decision_us']==now['reference_us']+100000
        assert current[vehicle]==waited[vehicle]==delayed[vehicle]
        equal += 1
        if sequence in prior:
            assert set(delayed)=={vehicle,road}
            assert payload(delayed[road])==payload(prior[sequence])
            assert delayed[road]['arrival_us']==lag['decision_us']
            paired += 1
        else:
            assert set(delayed)=={vehicle}
            openings += 1
        prior[sequence] = current[road]
    assert len(prior)==9
    assert counts=={'0ms_100ms_identical_payloads':equal,'200ms_vehicle_only_openings':openings,
                    '200ms_prior_road_frame':paired}


def confirmed_inputs():
    source = json.loads(SOURCE.read_bytes())
    assert source['nominal_deadline_us']==100000 and len(source['inputs'])==3
    official = {(r['seed'],r['nominal_binding']['schedule']['remote_delay_us']):r['schedule']
                for r in json.loads(COMPOSITION.read_bytes())['runs'] if r['split']=='official_test'}
    assert len(official)==9
    methods = set(source['inputs'][0]['replay_readbacks'])
    assert set(KNOWN_IDENTICAL) <= methods
    for row in source['inputs']:
        seed = row['seed']
        assert row['counts']=={'0ms_100ms_identical_payloads':1993,'200ms_vehicle_only_openings':9,
                               '200ms_prior_road_frame':1984}
        schedules = []
        for delay in (0,100000,200000):
            record = official[seed,delay]
            assert record['sha256']==row['schedule_sha256'][str(delay)]
            schedules.append([json.loads(line) for line in original_path(record).read_bytes().splitlines()])
        check_schedules(schedules,row['counts'])
        assert set(row['replay_readbacks']) == methods
        for method, item in row['replay_readbacks'].items():
            group = SEEDS.index(seed)*3
            for g,pin in zip((group,group+1),item['independent_replay_sha256'],strict=True):
                path = OUT/method/f'cohort{g}'/'independent-replay.json'
                assert digest(path)==pin
                proof = json.loads(path.read_bytes())
                assert proof['predictions_sha256']==item['identical_prediction_sha256']
            if 'converted_readbacks' in item:
                validate_converted_readbacks(method, group, seed, item)
    return source


def validate_converted_readbacks(method, group, seed, item):
    from join_native_rbf_ablation import ground_truth_pin

    predictions, grounds = [], set()
    for offset, (delay, pinned) in enumerate(zip(DELAYS, item['converted_readbacks'], strict=True)):
        g = group + offset
        folder = OUT/method/f'cohort{g}'
        replay = folder/'independent-replay.json'
        conversion = folder/'independent-conversion.json'
        assert digest(replay) == pinned['replay_sha256'] and digest(conversion) == pinned['conversion_sha256']
        upstream, proof = json.loads(replay.read_bytes()), json.loads(conversion.read_bytes())
        assert (proof['group'], proof['seed'], proof['delay_ms']) == (g, seed, delay)
        assert proof['frames'] == upstream['events'] == 1993 and proof['sequences'] == upstream['sequences'] == 9
        assert upstream['method'].lower() == method and upstream['cohort'] == g
        assert upstream['single_source_starts'] == (9 if delay == 200 else 0)
        assert proof['replay_archive_sha256'] == upstream['artifact_sha256']
        predictions.append(digest(folder/'converted/predictions.jsonl'))
        assert predictions[-1] == proof['predictions_sha256']
        truth = digest(folder/'converted/ground_truth.jsonl')
        assert truth == ground_truth_pin(proof)
        grounds.add(truth)
    assert predictions[0] == predictions[1] != predictions[2] and len(grounds) == 1


def check_available_threshold_pairs(source):
    pairs = {}
    for row in source['inputs']:
        seed = row['seed']
        group = SEEDS.index(seed)*3
        for method in row['replay_readbacks']:
            folders = [OUT/method/f'cohort{g}' for g in (group, group+1)]
            metrics = [folder/'independent-metrics.json' for folder in folders]
            counts = [folder/'independent-operating-counts.json' for folder in folders]
            if not all(path.is_file() for path in (*metrics, *counts)):
                continue
            formal = [json.loads(path.read_bytes()) for path in metrics]
            tables = [json.loads(path.read_bytes()) for path in counts]
            for offset, (metric, table) in enumerate(zip(formal, tables, strict=True)):
                assert metric['group'] == table['group'] == group+offset
                verify_metrics(metric, seed, DELAYS[offset])
                assert table['formal_receipt_sha256'] == digest(metrics[offset])
                assert len(table['sweep']) == metric['verified_thresholds']
            left, right = tables
            pairs.setdefault(method, {})[seed] = dict(
                formal_receipts_sha256=[digest(path) for path in metrics],
                operating_counts_sha256=[digest(path) for path in counts],
                thresholds=[len(table['sweep']) for table in tables],
                aggregate_metrics_equal=formal[0]['metrics'] == formal[1]['metrics'],
                native_summary_bytes_equal=left['source_sha256'] == right['source_sha256'],
                threshold_rows_equal=left['sweep'] == right['sweep'],
                operating_point_equal=left['operating_point'] == right['operating_point'])
    proof = dict(source_sha256=digest(SOURCE), delays_ms=[0,100],
                 eligible_pairs=len(source['inputs'])*len(source['inputs'][0]['replay_readbacks']),
                 available_pairs=sum(len(rows) for rows in pairs.values()), pairs=pairs)
    pending = THRESHOLD_PARITY.with_suffix('.partial')
    pending.write_text(json.dumps(proof, indent=2)+'\n')
    pending.replace(THRESHOLD_PARITY)
    return proof


def cohort_receipts(method, formal_pins, auxiliary_pins):
    from tools.event_track_v2x.stage1_sequence_statistics import sufficient

    records = {}
    assert len(formal_pins) == 9
    for group in range(9):
        seed,delay = SEEDS[group//3],DELAYS[group%3]
        folder = (OUT if method=='main' else OUT/method)/f'cohort{group}'
        formal = (ROOT/'formal-cohort-readbacks'/f'seed{seed}-delay{delay}-metrics.json'
                  if method=='main' else folder/'independent-metrics.json')
        metric = json.loads(formal.read_bytes())
        conversion_path = folder/'independent-conversion.json'
        conversion = json.loads(conversion_path.read_bytes())
        assert digest(formal)==formal_pins[group] and digest(conversion_path)==metric['conversion_sha256']
        assert conversion['frames']==metric['frames']==1993 and conversion['sequences']==9
        assert (conversion['group'],conversion['seed'],conversion['delay_ms'])==(group,seed,delay)
        assert digest(folder/'converted/ground_truth.jsonl')==conversion['ground_truth_sha256']
        record = dict(official=verify_metrics(metric,seed,delay),
                      gt_manifest=conversion['ground_truth_sha256'],official_receipt_sha256=formal_pins[group],
                      auxiliary_receipt_sha256=None)
        records[group] = record
        if auxiliary_pins is None:
            continue
        aux = ROOT/f'{method}-trackeval-readbacks'/f'trackeval-{group}.json'
        report = json.loads(aux.read_bytes())
        aux_sha = digest(aux)
        assert aux_sha==auxiliary_pins[str(group)]
        assert report['group']==group and report['frames']==1993
        assert report['method'].lower()==method and report['protocol']==PROTOCOL
        if method != 'main':
            assert report['formal_receipt_sha256']==formal_pins[group]
            assert report['native_archive_sha256']==metric['archive_sha256']
        order = sorted(report['per_sequence'])
        assert len(order)==9
        record.update(auxiliary=report['metrics'],stats=sufficient(report['sufficient_by_sequence'],order),
                      sequences=order,gt={seq:report['input']['files'][f'gt/{seq}.txt'] for seq in order},
                      auxiliary_receipt_sha256=aux_sha)
    return records


def summarize(records, comparison_offset):
    pairs = [(records[base],records[base+comparison_offset]) for base in range(0,9,3)]
    assert all(start['gt_manifest']==peer['gt_manifest'] for start,peer in pairs)
    official = {}
    for metric in FIELDS:
        values = [peer['official'][metric]-start['official'][metric] for start,peer in pairs]
        official[metric] = dict(mean=mean(values),sample_sd=stdev(values),per_seed=values)
    auxiliary = summarize_auxiliary(pairs) if records[0]['auxiliary_receipt_sha256'] is not None else None
    return dict(official=official,auxiliary=auxiliary)


def summarize_auxiliary(pairs):
    import numpy as np
    from tools.event_track_v2x.stage1_sequence_statistics import aggregate,draws,metric_values

    sequence_order = pairs[0][0]['sequences']
    _, weights = draws(len(sequence_order))
    full = np.ones((1,len(sequence_order)),dtype=np.int64)
    samples = []
    for start,peer in pairs:
        assert start['sequences']==peer['sequences']==sequence_order
        assert start['gt']==peer['gt'] and start['gt_manifest']==peer['gt_manifest']
        for row in (start,peer):
            independent = metric_values(aggregate(row['stats'],full))[0]
            assert np.allclose(independent,[row['auxiliary'][metric] for metric in AUX_FIELDS],
                               rtol=0,atol=1e-12)
        a,b = (metric_values(aggregate(row['stats'],weights)) for row in (start,peer))
        samples.append(b-a)
    averaged = np.mean(samples,axis=0)
    lower,upper = np.quantile(averaged,(.025,.975),axis=0)
    auxiliary = {}
    for index,metric in enumerate(AUX_FIELDS):
        values = [peer['auxiliary'][metric]-start['auxiliary'][metric] for start,peer in pairs]
        point = mean(values)
        auxiliary[metric] = dict(mean=point,lower95=float(lower[index]),upper95=float(upper[index]))
    return auxiliary


def join_if_ready():
    combined = ROOT/'native-methods-comparison.json'
    if not combined.exists() or not SOURCE.exists():
        return
    pins = json.loads(combined.read_bytes())['source_comparison_sha256']
    auxiliary_paths = {method:path for method in pins
                       if (path := ROOT/f'{method}-trackeval-pooled-bootstrap.json').is_file()}
    if not set(KNOWN_IDENTICAL)<=auxiliary_paths.keys():
        return
    inputs = dict(native_digest=digest(combined),schedule_digest=digest(SOURCE),
                  auxiliary={method:digest(path) for method,path in auxiliary_paths.items()})
    if OUTPUT.exists():
        prior = json.loads(OUTPUT.read_bytes())
        if prior.get('source_pins') == inputs and set(prior.get('by_method', {})) == {'main',*pins}:
            return OUTPUT
    source = confirmed_inputs()
    identical_methods = sorted(source['inputs'][0]['replay_readbacks'])
    peers = {}
    for method in pins:
        path = ROOT/f'{method}-official-comparison.json'
        assert digest(path)==pins[method]
        peers[method] = json.loads(path.read_bytes())['records']
    main_pins = [row['main_receipt_sha256'] for row in peers['m1']]
    assert all([r['main_receipt_sha256'] for r in rows]==main_pins for rows in peers.values())
    result, evidence = {}, {}
    for method in ('main',*pins):
        if method=='main':
            formal, auxiliary = main_pins, main_trackeval_receipts()
        else:
            formal = [r[f'{method}_receipt_sha256'] for r in peers[method]]
            auxiliary = None
            if method in auxiliary_paths:
                prior = json.loads(auxiliary_paths[method].read_bytes())
                assert prior['protocol']==PROTOCOL and prior['draws']==10000
                auxiliary = prior['method_receipts']
        records = cohort_receipts(method,formal,auxiliary)
        report = {delay:summarize(records,index) for index,delay in enumerate(DELAYS[1:],1)}
        if method in identical_methods:
            assert all(math.isclose(value,0,abs_tol=1e-12)
                       for v in report[100]['official'].values() for value in v['per_seed'])
            if auxiliary is not None:
                assert all(all(math.isclose(x,0,abs_tol=1e-12) for x in v.values())
                           for v in report[100]['auxiliary'].values())
        result[method] = report
        evidence[method] = [dict(group=g,official_sha256=r['official_receipt_sha256'],
                                 auxiliary_sha256=r['auxiliary_receipt_sha256'])
                            for g,r in records.items()]
    lines = ['# V2V 名义延迟配对结果','',
        '每种方法在同一随机种子、九条序列内，与自身的 0 ms 档配对。'
        '原生指标报告三个种子的平均差值。HOTA 使用 10,000 次序列级配对重采样。','',
        '固定决策截止为 100 ms。' + '、'.join(TITLES[method] for method in identical_methods)
        + ' 的 0 与 100 ms 两端检测载荷和预测一致。'
        '200 ms 有 9 个仅车端起始事件和 1,984 个使用上一帧路端检测的事件。','',
        '| 方法 | 延迟（ms） | ΔAMOTA | ΔAMOTP | ΔsAMOTA | ΔHOTA [95% 区间] |',
        '|---|---:|---:|---:|---:|---:|']
    for method, reports in result.items():
        title = 'Recover Before Fuse' if method=='main' else TITLES[method]
        for delay,row in reports.items():
            native = ' | '.join(f'{row["official"][key]["mean"]:+.5f}' for key in FIELDS)
            h = row['auxiliary']['HOTA'] if row['auxiliary'] is not None else None
            interval = f'{h["mean"]:+.5f} [{h["lower95"]:+.5f}, {h["upper95"]:+.5f}]' if h else '待验收'
            lines.append(f'| {title} | {delay} | {native} | {interval} |')
    doc = dict(source_pins=inputs, identical_prediction_methods=identical_methods,
               bootstrap_seed=1337,draws=10000,reference_delay_ms=0,cohort_receipts=evidence,by_method=result)
    pending = OUTPUT.with_suffix('.partial')
    pending.write_text(json.dumps(doc,indent=2)+'\n')
    OUTPUT.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    pending.replace(OUTPUT)
    print(OUTPUT,flush=True)
    return OUTPUT


if __name__ == '__main__':
    join_if_ready()
    if SOURCE.is_file():
        check_available_threshold_pairs(confirmed_inputs())
