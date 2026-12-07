"""Bind native single-threshold counts to the nine independent threshold sweeps."""
import json
from pathlib import Path
import re
from statistics import mean, stdev

from collect_native_clearml import OUT
from read_native_metric_receipt import digest

ROOT = Path(__file__).resolve().parent
SUMMARY = 'AB3DMOT/results/v2v4real/rbf_vehicle/summary_car_average_eval3D.txt'
LABELS = {'TP': 'True Positives', 'FP': 'False Positives', 'FN': 'False Negatives',
          'IDS': 'ID-switches', 'Frag': 'Fragmentations'}


def operating_point(summary, sweep):
    best = summary.split('evaluation: best results with single threshold')[1]
    best = best.split('evaluation: average over recall')[0]
    counts = {key: int(re.search(rf'^{label} +([0-9]+)$', best, re.MULTILINE)[1])
              for key, label in LABELS.items()}
    mota = re.search(r'^Multiple Object Tracking Accuracy \(MOTA\) +([-0-9.]+)$', best, re.MULTILINE)[1]
    motp = re.search(r'^Multiple Object Tracking Precision \(MOTP\) +([-0-9.]+)$', best, re.MULTILINE)[1]
    def errors(row):
        return row['FP'] + row['FN'] + row['IDS']

    gt = counts['TP'] + counts['FN']
    assert gt == 31419 and mota == format(1 - errors(counts) / gt, '.4f')
    # Integer error counts rank thresholds without relying on rounded MOTA.
    winner = min(sweep, key=errors, default=None)
    if winner is None or errors(winner) >= gt:
        # The evaluator keeps its default when no swept threshold has positive MOTA.
        return dict(**counts, confidence=None, target_recall=None, MOTA=mota, MOTP=motp)
    assert counts == {key: winner[key] for key in LABELS} and motp == winner['MOTP']
    return dict(**counts, confidence=winner['confidence'], target_recall=winner['recall'], MOTA=mota, MOTP=motp)


def main():
    receipts = ROOT / 'remaining-native-counts.json'
    sweeps = json.loads(receipts.read_bytes())
    records = []
    for group, sweep in enumerate(sweeps):
        seed, delay = (1337, 2027, 3407)[group // 3], (0, 100, 200)[group % 3]
        formal = OUT / f'cohort{group}' / 'formal'
        source = formal / SUMMARY
        report = json.loads((formal / 'report.json').read_bytes())
        proof_path = ROOT / 'formal-cohort-readbacks' / f'seed{seed}-delay{delay}-metrics.json'
        proof = json.loads(proof_path.read_bytes())
        assert (sweep['group'] == group and proof['seed'] == seed and proof['delay_ms'] == delay
                and proof['metrics'] == report['metrics'] and proof['frames'] == 1993)
        sha = digest(source)
        assert sha == report['artifacts'][SUMMARY] == sweep['source_sha256']
        records.append(dict(group=group, seed=seed, delay_ms=delay, source_sha256=sha,
                            formal_receipt_sha256=digest(proof_path),
                            **operating_point(source.read_text(), sweep['thresholds'])))

    assert len(records) == 9
    fields = ('FP', 'FN', 'IDS', 'Frag')
    lines = ['# V2V 官方 test 原生单阈值计数', '',
             '每组采用原生评价摘要的单阈值结果，并核对该结果对应本组扫阈值中最高 MOTA。'
             '各组阈值可不同。每档给出三个种子的均值与样本标准差。', '',
             '| 延迟（ms） | FP | FN | IDS | Frag |', '|---:|---:|---:|---:|---:|']
    for delay in (0, 100, 200):
        rows = [r for r in records if r['delay_ms'] == delay]
        values = [[r[k] for r in rows] for k in fields]
        cells = ' | '.join(f'{mean(v):.2f} ± {stdev(v):.2f}' for v in values)
        lines.append(f'| {delay} | {cells} |')
    (ROOT / 'native-operating-counts.json').write_text(json.dumps(
        dict(sweep_receipt_sha256=digest(receipts), records=records), indent=2) + '\n')
    (ROOT / 'native-operating-counts.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-3:]))


if __name__ == '__main__':
    main()
