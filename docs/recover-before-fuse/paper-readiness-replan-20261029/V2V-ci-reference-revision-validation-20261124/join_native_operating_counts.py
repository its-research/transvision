"""Summarize raw official single-threshold counts for independently accepted methods."""
import json
from statistics import mean, stdev

from collect_native_clearml import OUT
from compare_native_m1_counts import decompose
from join_native_m1_metrics import DELAYS, ROOT, SEEDS, TITLES, verify_metrics
from native_operating_counts import LABELS, SUMMARY, operating_point
from read_native_metric_receipt import digest

FIELDS = ('FP','FN','IDS','Frag')


def checked_point(point, sweep):
    if any(type(point[key]) is not int or point[key] < 0 for key in LABELS):
        raise ValueError('native operating counts must be nonnegative integers')
    assert point['TP']+point['FN']==31419
    error = lambda row: row['FP']+row['FN']+row['IDS']
    assert point['MOTA']==format(1-error(point)/31419,'.4f')
    winner = min(sweep,key=error)
    if error(winner)<31419:
        assert all(point[key]==winner[key] for key in LABELS)
        assert point['confidence']==winner['confidence']
        assert point['target_recall']==winner['recall'] and point['MOTP']==winner['MOTP']
    else:
        assert point['confidence'] is None and point['target_recall'] is None
    return point


def read_main_counts():
    path = ROOT/'native-operating-counts.json'
    audit = json.loads(path.read_bytes())
    sweeps = ROOT/'remaining-native-counts.json'
    assert audit['sweep_receipt_sha256']==digest(sweeps)
    sources = json.loads(sweeps.read_bytes())
    assert len(audit['records'])==len(sources)==9
    result = []
    for group, (row,sweep) in enumerate(zip(audit['records'],sources,strict=True)):
        seed,delay = SEEDS[group//3],DELAYS[group%3]
        formal = ROOT/'formal-cohort-readbacks'/f'seed{seed}-delay{delay}-metrics.json'
        summary = OUT/f'cohort{group}'/'formal'/SUMMARY
        metrics = json.loads(formal.read_bytes())
        assert row['group']==sweep['group']==group and row['seed']==seed and row['delay_ms']==delay
        assert row['formal_receipt_sha256']==digest(formal)
        assert row['source_sha256']==sweep['source_sha256']==digest(summary)
        verify_metrics(metrics,seed,delay)
        assert len(sweep['thresholds'])==metrics['verified_thresholds']
        point = operating_point(summary.read_text(),sweep['thresholds'])
        assert all(row[key]==value for key,value in point.items())
        result.append(dict(group=group,seed=seed,delay_ms=delay,
            formal_receipt_sha256=digest(formal),count_receipt_sha256=digest(path),
            threshold_count=len(sweep['thresholds']),source_sha256=row['source_sha256'],
            values=checked_point(point,sweep['thresholds'])))
    return result


def read_counts(method, comparison):
    accepted = json.loads(comparison.read_bytes())['records']
    assert [(r['seed'],r['delay_ms']) for r in accepted]==[(s,d) for s in SEEDS for d in DELAYS]
    result = []
    for group, row in enumerate(accepted):
        assert row['cohort']==group
        seed,delay = row['seed'],row['delay_ms']
        folder = OUT/method/f'cohort{group}'
        metrics_path = folder/'independent-metrics.json'
        counts_path = folder/'independent-operating-counts.json'
        metrics = json.loads(metrics_path.read_bytes())
        counts = json.loads(counts_path.read_bytes())
        assert counts['group']==metrics['group']==group
        assert digest(metrics_path)==counts['formal_receipt_sha256']==row[f'{method}_receipt_sha256']
        assert verify_metrics(metrics,seed,delay)==row[method]
        assert len(counts['sweep'])==metrics['verified_thresholds']
        result.append(dict(group=group,seed=seed,delay_ms=delay,
            formal_receipt_sha256=digest(metrics_path),count_receipt_sha256=digest(counts_path),
            threshold_count=len(counts['sweep']),source_sha256=counts['source_sha256'],
            values=checked_point(counts['operating_point'],counts['sweep'])))
    return result


def combine_operating_counts():
    main_comparison = ROOT/'native-methods-comparison.json'
    if not main_comparison.exists() or not (ROOT/'native-operating-counts.json').exists():
        return
    method_pins = json.loads(main_comparison.read_bytes())['source_comparison_sha256']
    records = {'main':read_main_counts()}
    for method,pin in method_pins.items():
        source = ROOT/f'{method}-official-comparison.json'
        assert digest(source)==pin
        records[method] = read_counts(method,source)

    summaries = {delay:{} for delay in DELAYS}
    lines = ['# V2V 官方 test 原生单阈值计数对照','',
             '每种方法和种子使用该组原生评价器的最高 MOTA 单阈值计数。'
             '未出现正 MOTA 时使用评价器记录的默认计数。'
             '各组的置信度阈值可能不同。表中为每档三个种子的原始计数均值与样本标准差。','',
             '| 延迟（ms） | 方法 | FP | FN | IDS | Frag |','|---:|---|---:|---:|---:|---:|']
    for delay,rows in summaries.items():
        for method,groups in records.items():
            subset = [r['values'] for r in groups if r['delay_ms']==delay]
            assert len(subset)==3
            stats = {key:dict(mean=mean(v[key] for v in subset),sample_sd=stdev(v[key] for v in subset))
                     for key in FIELDS}
            rows[method] = stats
            cells = ' | '.join(f'{stats[key]["mean"]:.2f} ± {stats[key]["sample_sd"]:.2f}' for key in FIELDS)
            title = 'Recover Before Fuse' if method=='main' else TITLES[method]
            lines.append(f'| {delay} | {title} | {cells} |')
    decompositions = matched_recall_decompositions(records,lines)
    output = ROOT/'native-methods-operating-counts.json'
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(dict(source_main_table_sha256=digest(main_comparison),
                        records=records,three_seed_summary=summaries,
                        matched_recall_amota_decomposition=decompositions),indent=2)+'\n')
    output.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    pending.replace(output)
    print(output,flush=True)
    return output


def matched_recall_decompositions(records, lines):
    main_sweeps = json.loads((ROOT/'remaining-native-counts.json').read_bytes())
    lines.extend(['', '## 按共同召回档位分解 AMOTA 差值', '',
                  '差值为各方法减主方法。FP、FN、IDS 的正值表示对应错误次数较少。'
                  '仅一方具有的目标召回档位单独计入差值。表中为三个种子的平均贡献。', '',
                  '| 延迟（ms） | 方法 | FP | FN | IDS | 非共同档位 | ΔAMOTA |',
                  '|---:|---|---:|---:|---:|---:|---:|'])
    effects = {}
    for method, groups in records.items():
        if method == 'main':
            continue
        rows = []
        for row in groups:
            group,seed,delay = row['group'],row['seed'],row['delay_ms']
            folder = OUT/method/f'cohort{group}'
            main_dir = OUT/f'cohort{group}'
            a = ROOT/'formal-cohort-readbacks'/f'seed{seed}-delay{delay}-metrics.json'
            b = folder/'independent-metrics.json'
            count_path = folder/'independent-operating-counts.json'
            assert digest(b)==row['formal_receipt_sha256'] and digest(count_path)==row['count_receipt_sha256']
            assert digest(a)==records['main'][group]['formal_receipt_sha256']
            gt = [json.loads((base/'independent-conversion.json').read_bytes())['ground_truth_sha256']
                  for base in (main_dir,folder)]
            assert gt[0]==gt[1]
            terms = decompose(main_sweeps[group]['thresholds'],json.loads(count_path.read_bytes())['sweep'],
                              *(json.loads(p.read_bytes())['metrics']['AMOTA'] for p in (a,b)))
            terms['method_only_targets'] = terms.pop('m1_only_targets')
            terms['method_minus_main_AMOTA'] = terms.pop('m1_minus_main_AMOTA')
            rows.append(dict(group=group,seed=seed,delay_ms=delay,**terms))
        effects[method] = rows
        for delay in DELAYS:
            selected = [r for r in rows if r['delay_ms']==delay]
            columns = [mean(r['matched_target_contributions'][k] for r in selected)
                       for k in ('FP','FN','IDS')]
            columns.extend(mean(r[k] for r in selected)
                           for k in ('unmatched_target_contribution','method_minus_main_AMOTA'))
            cells = ' | '.join(f'{v:+.5f}' for v in columns)
            lines.append(f'| {delay} | {TITLES[method]} | {cells} |')
    return effects


if __name__ == '__main__':
    combine_operating_counts()
