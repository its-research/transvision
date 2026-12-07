"""Decompose the native M1 minus main AMOTA gap over matched recall targets."""
import json
import math

from collect_native_clearml import OUT
from native_operating_counts import ROOT
from read_native_metric_receipt import digest

GT_OBJECTS = 31419
RECALL_BINS = 40
ERROR_FIELDS = ('FP', 'FN', 'IDS')


def errors(row):
    assert row['TP'] + row['FN'] == GT_OBJECTS
    return sum(row[key] for key in ERROR_FIELDS)


def decompose(main_sweep, m1_sweep, main_amota, m1_amota):
    main = {row['recall']: row for row in main_sweep}
    m1 = {row['recall']: row for row in m1_sweep}
    assert len(main) == len(main_sweep) and len(m1) == len(m1_sweep)
    shared = sorted(main.keys() & m1.keys())
    only_main = sorted(main.keys() - m1.keys())
    only_m1 = sorted(m1.keys() - main.keys())
    contributions = {
        key: sum(main[r][key] - m1[r][key] for r in shared) / (GT_OBJECTS * RECALL_BINS)
        for key in ERROR_FIELDS
    }
    unmatched = (math.fsum(1 - errors(m1[r]) / GT_OBJECTS for r in only_m1)
                 - math.fsum(1 - errors(main[r]) / GT_OBJECTS for r in only_main)) / RECALL_BINS
    delta = m1_amota - main_amota
    assert abs(math.fsum([*contributions.values(), unmatched]) - delta) <= 2e-12
    return dict(shared_targets=len(shared), main_only_targets=only_main, m1_only_targets=only_m1,
                matched_target_contributions=contributions, unmatched_target_contribution=unmatched,
                m1_minus_main_AMOTA=delta)


def main():
    sweep_path = ROOT / 'remaining-native-counts.json'
    results = []
    for group, main_sweep in enumerate(json.loads(sweep_path.read_bytes())):
        seed, delay = (1337, 2027, 3407)[group // 3], (0, 100, 200)[group % 3]
        folder = OUT / 'm1' / f'cohort{group}'
        m1_counts = folder / 'independent-operating-counts.json'
        if not m1_counts.exists():
            continue
        main_receipt = ROOT / 'formal-cohort-readbacks' / f'seed{seed}-delay{delay}-metrics.json'
        m1_receipt = folder / 'independent-metrics.json'
        a, b = (json.loads(path.read_bytes()) for path in (main_receipt, m1_receipt))
        m1 = json.loads(m1_counts.read_bytes())
        assert group == main_sweep['group'] == m1['group'] == b['group']
        assert m1['formal_receipt_sha256'] == digest(m1_receipt)
        assert a['verified_thresholds'] == len(main_sweep['thresholds'])
        assert b['verified_thresholds'] == len(m1['sweep'])
        p = folder / 'independent-conversion.json'
        q = OUT / f'cohort{group}' / 'independent-conversion.json'
        assert json.loads(p.read_bytes())['ground_truth_sha256'] == json.loads(q.read_bytes())['ground_truth_sha256']
        result = decompose(main_sweep['thresholds'], m1['sweep'], a['metrics']['AMOTA'], b['metrics']['AMOTA'])
        results.append(dict(group=group, seed=seed, delay_ms=delay, main_receipt_sha256=digest(main_receipt),
                            m1_counts_sha256=digest(m1_counts), **result))
    if len(results) < 9:
        print(f'M1 comparison counts independently available {len(results)}/9')
        return
    path = ROOT / 'm1-amota-count-decomposition.json'
    path.write_text(json.dumps(dict(main_sweep_sha256=digest(sweep_path), groups=results), indent=2) + '\n')
    print(path)


if __name__ == '__main__':
    main()
