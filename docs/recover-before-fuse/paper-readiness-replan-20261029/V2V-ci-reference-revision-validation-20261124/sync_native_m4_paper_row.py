"""Verify the ICME preview table and append methods only from all nine formal receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from collect_pair_trackeval import FIELDS as AUX_FIELDS, PROTOCOL
from join_native_m1_metrics import DELAYS, FIELDS, OUT, ROOT, SEEDS, summarize, verify_metrics
from read_native_metric_receipt import digest

TABLE = Path('/Users/lbin/thesis/tracking/recover-before-fuse/icme2027/sections/v2v-native-results.tex')
AUX_TABLE = TABLE.with_name('v2v-auxiliary-results.tex')
LABELS = {'main':'RBF','m1':'M1','learned-ci':'Learned+CI','m2':'M2','m3':'M3'}
PAPER_ADDITIONS = {'m4':'M4','m0':'M0'}


def line(label, summary, method):
    cells = []
    for delay in DELAYS:
        scores = summary[str(delay)][method]
        cells.extend(rf"\shortstack[r]{{${scores[k]['mean']:.3f}$\\$\pm {scores[k]['sample_sd']:.3f}$}}"
                     for k in FIELDS)
    name = rf"\shortstack[l]{{{label}\\\phantom{{0}}}}"
    return ' & '.join([name,*cells])+' \\\\'


def check_rows(source, summary):
    verified = []
    for method,label in (LABELS | PAPER_ADDITIONS).items():
        prefix = rf"\shortstack[l]{{{label}"
        actual = [row for row in source.splitlines() if row.startswith(prefix)]
        if method in PAPER_ADDITIONS and not actual:
            continue
        expect = line(label,summary,method)
        if actual != [expect]:
            raise ValueError(f'paper row differs from accepted {label} metrics')
        verified.append(method)
    return verified


def accepted_formal(summary, method):
    label = PAPER_ADDITIONS[method]
    evidence = ROOT/f'{method}-official-comparison.json'
    if not evidence.exists():
        return False
    if summary['source_comparison_sha256'].get(method) != digest(evidence):
        raise ValueError(f'combined table needs the current {label} comparison receipt')
    rows = json.loads(evidence.read_bytes())['records']
    if [(r['cohort'],r['seed'],r['delay_ms']) for r in rows] != [
            (i,s,d) for i,(s,d) in enumerate((seed,delay) for seed in SEEDS for delay in DELAYS)]:
        raise ValueError(f'{label} requires 3 seeds × 3 delays')
    for row in rows:
        cohort,seed,delay = (row[k] for k in ('cohort','seed','delay_ms'))
        receipt = OUT/method/f'cohort{cohort}'/'independent-metrics.json'
        observed = json.loads(receipt.read_bytes())
        if (digest(receipt) != row[f'{method}_receipt_sha256'] or observed['group'] != cohort
                or verify_metrics(observed,seed,delay) != row[method]):
            raise ValueError(f'{label} independent receipt mismatch for cohort {cohort}')
    computed = summarize(rows,('main',method))
    if any(computed[delay][method] != summary['three_seed_summary'][str(delay)][method] for delay in DELAYS):
        raise ValueError(f'{label} three-seed averages differ from the verified receipts')
    return True


def insert(source, summary, evidence_sha, accepted):
    rows = check_rows(source,summary)
    for method,label in accepted.items():
        if method in rows:
            continue
        if source.count('\\bottomrule\n') != 1:
            raise ValueError('expected one table footer')
        source = source.replace('\\bottomrule\n',
            '\\addlinespace[2pt]\n'+line(label,summary,method)+'\n\\bottomrule\n')
    header = f'% Source: native-methods-comparison.json (SHA-256 {evidence_sha})'
    old,tail = source.split('\n',1)
    if not old.startswith('% Source: native-methods-comparison.json (SHA-256 '):
        raise ValueError('unexpected paper source header')
    return header+'\n'+tail


def aux_line(label, delay, scores):
    cells = [rf"${scores[k]['mean']:.4f} \pm {scores[k]['sample_sd']:.4f}$" for k in AUX_FIELDS]
    return ' & '.join([str(delay),label,*cells])+' \\\\'


def insert_auxiliary(source, summary, evidence_sha, accepted):
    checked = 0
    for delay in DELAYS:
        previous = None
        for method,label in (LABELS | PAPER_ADDITIONS).items():
            prefix = f'{delay} & {label} & '
            rows = [row for row in source.splitlines() if row.startswith(prefix)]
            if method in PAPER_ADDITIONS and method not in accepted:
                if rows:
                    raise ValueError(f'auxiliary table contains {label} without complete receipts')
                continue
            expected = aux_line(label,delay,summary[str(delay)][method])
            if method in accepted and not rows:
                anchor = f'\n{previous}\n'
                if source.count(anchor) != 1:
                    raise ValueError(f'expected one insertion anchor at {delay} ms')
                source = source.replace(anchor,anchor+expected+'\n')
            elif rows != [expected]:
                raise ValueError(f'auxiliary table differs from {label} at {delay} ms')
            previous = expected
            checked += len(AUX_FIELDS)
    if accepted:
        old,tail = source.split('\n',1)
        if not old.startswith('% Source: native-methods-trackeval-comparison.json (SHA-256 '):
            raise ValueError('unexpected auxiliary source header')
        source = f'% Source: native-methods-trackeval-comparison.json (SHA-256 {evidence_sha})\n'+tail
    return source,checked


def accepted_auxiliary(comparison, method):
    label = PAPER_ADDITIONS[method]
    proof = ROOT/f'{method}-trackeval-pooled-bootstrap.json'
    if not proof.exists():
        return False
    if comparison['pooled_bootstrap_sha256'].get(method) != digest(proof):
        raise ValueError(f'auxiliary comparison needs the current {label} readback')
    data = json.loads(proof.read_bytes())
    if (data['method'].lower() != method or data['protocol'] != PROTOCOL
            or data['seeds'] != list(SEEDS) or data['draws'] != 10000):
        raise ValueError(f'{label} auxiliary protocol or seed coverage differs')
    pins = data['method_receipts']
    if set(pins) != {str(g) for g in range(9)}:
        raise ValueError(f'all nine {label} auxiliary receipts are required')
    results = []
    for g in range(9):
        path = ROOT/f'{method}-trackeval-readbacks'/f'trackeval-{g}.json'
        row = json.loads(path.read_bytes())
        native = OUT/method/f'cohort{g}'/'independent-metrics.json'
        if (digest(path) != pins[str(g)] or row['group'] != g or row['method'].lower() != method
                or row['protocol'] != PROTOCOL or row['frames'] != 1993 or len(row['per_sequence']) != 9
                or set(row['metrics']) != set(AUX_FIELDS)
                or row['formal_receipt_sha256'] != digest(native)):
            raise ValueError(f'{label} auxiliary receipt or native binding mismatch for group {g}')
        results.append(row['metrics'])
    for offset,delay in enumerate(DELAYS):
        expected = comparison['three_seed_summary'][str(delay)][method]
        for k in AUX_FIELDS:
            values = [results[g][k] for g in range(offset,9,3)]
            if expected[k] != dict(mean=mean(values),sample_sd=stdev(values)):
                raise ValueError(f'{label} auxiliary table differs from recomputed three-seed summary')
    return True


def write_table(path, current, update):
    if path.read_text() != current:
        raise ValueError('paper table changed during verification')
    with NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as file:
        file.write(update)
    Path(file.name).replace(path)


def sync_auxiliary(write, quiet=False):
    raw = (ROOT/'native-methods-trackeval-comparison.json').read_bytes()
    data = json.loads(raw)
    accepted = {method for method in PAPER_ADDITIONS if accepted_auxiliary(data,method)}
    current = AUX_TABLE.read_text()
    update,checked = insert_auxiliary(current,data['three_seed_summary'],
                                      hashlib.sha256(raw).hexdigest(),accepted)
    changed = write and update != current
    if changed:
        write_table(AUX_TABLE,current,update)
    if changed or not quiet:
        print(f'{checked} auxiliary cells match; paper written: {changed}',flush=True)
    return changed


def main(write, quiet=False):
    evidence = ROOT/'native-methods-comparison.json'
    raw = evidence.read_bytes()
    compar = json.loads(raw)
    summary = compar['three_seed_summary']
    current = TABLE.read_text()
    methods = check_rows(current,summary)
    accepted = {method: label for method,label in PAPER_ADDITIONS.items()
                if accepted_formal(compar,method)}
    for method in PAPER_ADDITIONS.keys() & set(methods):
        if method not in accepted:
            raise ValueError(f'paper contains {PAPER_ADDITIONS[method]} without complete formal receipts')
    if not accepted:
        if not quiet:
            print(f'{len(methods)*9} existing cells match; new methods wait for final receipts')
        return False
    update = insert(current,summary,hashlib.sha256(raw).hexdigest(),accepted)
    cells = len(check_rows(update,summary))*len(DELAYS)*len(FIELDS)
    changed = write and update != current
    if changed:
        write_table(TABLE,current,update)
    if changed or not quiet:
        print(f'{cells} cells match; paper written: {changed}',flush=True)
    return changed


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--auxiliary',action='store_true')
    options = parser.parse_args()
    (sync_auxiliary if options.auxiliary else main)(options.write)
