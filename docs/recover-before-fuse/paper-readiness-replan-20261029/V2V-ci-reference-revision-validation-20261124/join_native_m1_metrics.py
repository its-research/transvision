"""Join nine independently accepted native baseline receipts for the paper table."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from audit_native_identity_baselines import CONFIGS
from prepare_native_rbf_ablation_inputs import NATIVE_METHODS as ABLATIONS
from collect_native_clearml import OUT
from read_native_metric_receipt import digest

IDENTITY_METHODS = (*CONFIGS,*ABLATIONS)

ROOT = Path(__file__).resolve().parent
SEEDS = (1337, 2027, 3407)
DELAYS = (0, 100, 200)
FIELDS = ('AMOTA', 'AMOTP', 'sAMOTA')
TITLES = {'m0': 'M0', 'm1': 'M1', 'm2': 'M2', 'm3': 'M3', 'm4': 'M4',
          'learned-ci': 'learned+CI', 'geometry': '几何基线',
          **{method: method for method in IDENTITY_METHODS}}


def verify_metrics(record, seed, delay):
    values = record['metrics']
    if (record['seed'] != seed or record['delay_ms'] != delay or record['frames'] != 1993
            or record['sequences'] != 9 or set(values) != set(FIELDS)
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in values.values())
            or not 0 < record['verified_thresholds'] <= 40):
        raise ValueError(f'invalid formal receipt for {seed}/{delay}')
    return values


def summarize(records, methods):
    summary = {}
    for delay in DELAYS:
        cohort = [r for r in records if r['delay_ms']==delay]
        assert [r['seed'] for r in cohort]==list(SEEDS)
        summary[delay] = {}
        for method in methods:
            values = {k:[r[method][k] for r in cohort] for k in FIELDS}
            summary[delay][method] = {k:dict(mean=mean(v),sample_sd=stdev(v)) for k,v in values.items()}
    return summary


def join(baseline='m1'):
    title = TITLES[baseline]
    records = []
    for group in range(9):
        seed, delay = SEEDS[group//3], DELAYS[group%3]
        cohort = OUT / baseline / f'cohort{group}'
        path = cohort / 'independent-metrics.json'
        if not path.exists():
            continue
        receipt = json.loads(path.read_bytes())
        assert receipt['group'] == group and receipt['conversion_sha256'] == digest(cohort/'independent-conversion.json')
        method = verify_metrics(receipt, seed, delay)
        main_path = ROOT / 'formal-cohort-readbacks' / f'seed{seed}-delay{delay}-metrics.json'
        reference = verify_metrics(json.loads(main_path.read_bytes()), seed, delay)
        records.append({'cohort': group, 'seed': seed, 'delay_ms': delay, baseline: method,
                        'main': reference, f'{baseline}_receipt_sha256': digest(path),
                        'main_receipt_sha256': digest(main_path)})
    if len(records) < 9:
        print(f'{title} formal comparison waiting for independent receipts {len(records)}/9')
        return
    summary = summarize(records,('main',baseline))
    lines = [f'# V2V 官方 test 同协议 {title} 对照', '',
             '每档延迟使用三个种子。两种方法均覆盖官方 test 九条序列，每组 1,993 帧。'
             '表中使用原生评价器三项指标的均值与样本标准差。', '',
             '| 延迟（ms） | 方法 | AMOTA | AMOTP | sAMOTA |',
             '|---:|---|---:|---:|---:|']
    for delay, methods in summary.items():
        for method, label in (('main', 'Recover Before Fuse'), (baseline, title)):
            cells = ' | '.join(f'{methods[method][k]["mean"]:.8f} ± {methods[method][k]["sample_sd"]:.8f}' for k in FIELDS)
            lines.append(f'| {delay} | {label} | {cells} |')
    evidence = ROOT / f'{baseline}-official-comparison.json'
    evidence.write_text(json.dumps(dict(records=records, three_seed_summary=summary), indent=2) + '\n')
    (ROOT/f'{baseline}-official-comparison.md').write_text('\n'.join(lines) + '\n')
    print(evidence, flush=True)
    return evidence


def combine():
    """Build one paper comparison from complete, independently joined methods."""
    ordered = ('m1','learned-ci','geometry','m0','m2','m3','m4',*IDENTITY_METHODS)
    combined = {}
    sources = {}
    for method in ordered:
        path = ROOT/f'{method}-official-comparison.json'
        if not path.exists():
            continue
        accepted = json.loads(path.read_bytes())
        rows = accepted['records']
        assert [(r['seed'],r['delay_ms']) for r in rows]==[(s,d) for s in SEEDS for d in DELAYS]
        for r in rows:
            seed,delay,group = r['seed'],r['delay_ms'],r['cohort']
            main = ROOT/'formal-cohort-readbacks'/f'seed{seed}-delay{delay}-metrics.json'
            subject = OUT/method/f'cohort{group}'/'independent-metrics.json'
            assert digest(main)==r['main_receipt_sha256'] and digest(subject)==r[f'{method}_receipt_sha256']
            assert verify_metrics(json.loads(main.read_bytes()),seed,delay)==r['main']
            assert verify_metrics(json.loads(subject.read_bytes()),seed,delay)==r[method]
        for delay,stats in summarize(rows,('main',method)).items():
            group = combined.setdefault(delay,{})
            reference = stats['main']
            assert group.setdefault('main',reference)==reference
            group[method] = stats[method]
        sources[method] = digest(path)
    if not sources:
        return
    lines = ['# V2V 官方 test 的 merged vehicle 指标对照','',
             '各方法覆盖官方 test 九条序列，每组 1,993 帧。每档汇报三个种子的均值与样本标准差。'
             'AMOTP 为原生 3D IoU，数值越高表示定位匹配越好。','',
             '| 延迟（ms） | 方法 | AMOTA | AMOTP | sAMOTA |',
             '|---:|---|---:|---:|---:|']
    for delay,methods in combined.items():
        for method,scores in methods.items():
            title = 'Recover Before Fuse' if method=='main' else TITLES[method]
            cells = ' | '.join(f'{scores[k]["mean"]:.8f} ± {scores[k]["sample_sd"]:.8f}' for k in FIELDS)
            lines.append(f'| {delay} | {title} | {cells} |')
    evidence = ROOT/'native-methods-comparison.json'
    evidence.write_text(json.dumps(dict(source_comparison_sha256=sources,three_seed_summary=combined),indent=2)+'\n')
    from join_native_operating_counts import combine_operating_counts

    if combine_operating_counts():
        lines.extend(['', '[单阈值计数和共同召回档位分解](native-methods-operating-counts.md)'])
    (ROOT/'native-methods-comparison.md').write_text('\n'.join(lines)+'\n')
    print(evidence,flush=True)
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', choices=TITLES, default='m1')
    parser.add_argument('--combined',action='store_true')
    args = parser.parse_args()
    if args.combined:
        combine()
    else:
        join(args.baseline)
