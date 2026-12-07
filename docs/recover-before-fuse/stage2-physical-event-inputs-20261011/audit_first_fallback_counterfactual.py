"""Read-only first-event legal-history enumeration; no tracker imports or replay."""
import argparse
import decimal
import hashlib
import json
import sqlite3
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder, pins):
    for name, digest in pins.items():
        if sha(folder / name) != digest:
            raise ValueError('original input SHA changed: ' + name)
    observations = json.loads((folder / 'input.json').read_bytes())['observations']
    rows = json.loads((folder / 'factors.json').read_bytes())['rows']
    event = json.loads((folder / '100000-audit.json').read_bytes())
    if len(event['components']) != 1:
        raise ValueError('original single-component event required')
    component = event['components'][0]
    if component['nodes'] != 8 or not event['global_fallback_used']:
        raise ValueError('first fallback scope changed')
    D = decimal.Decimal
    decimal.getcontext().prec = 80
    states = {(): D(1)}
    for index, row in enumerate(rows[:8]):
        following = {}
        for roots, mass in states.items():
            forbidden = {roots[j] for j in range(index) if
                         (observations[j]['source_id'], observations[j]['frame_id']) ==
                         (observations[index]['source_id'], observations[index]['frame_id'])}
            for parent, weight in row['choices']:
                if parent != -1 and not 0 <= parent < index:
                    raise ValueError('noncausal factor parent')
                root = index if parent == -1 else roots[parent]
                if parent >= 0 and root in forbidden:
                    continue
                key = roots + (root,)
                following[key] = following.get(key, D(0)) + mass * D.from_float(weight).exp()
        states = following
    total = sum(states.values(), D(0))
    marginal = [{} for _ in range(8)]
    for roots, mass in states.items():
        for i, root in enumerate(roots):
            marginal[i][root] = marginal[i].get(root, D(0)) + mass / total
    def risk(roots):
        return sum((1 - marginal[i].get(root, D(0)) for i, root in enumerate(roots)), D(0)) / 8
    with sqlite3.connect((folder / 'tracker.sqlite').as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        prefixes = {h: (parent, depth, root) for h, parent, depth, root in
                    db.execute('SELECT h,parent,depth,root FROM pc1_prefixes')}
    def roots_for(handle):
        result = {}
        while handle:
            parent, depth, root = prefixes[handle]
            result[depth - 1] = root
            handle = parent
        return tuple(result[i] for i in range(8))
    optimum = min(map(risk, states))
    candidates = [{'handle': leaf['handle'], 'risk': str(risk(roots_for(leaf['handle']))),
                   'regret': str(risk(roots_for(leaf['handle'])) - optimum)}
                  for leaf in component['active']]
    best_mass = sum(sorted(states.values(), reverse=True)[:4], D(0)) / total
    fallback_risk = risk(roots_for(component['fallback_handle']))
    for name, digest in pins.items():
        if sha(folder / name) != digest:
            raise ValueError('original inputs changed during audit')
    return {'case': folder.name, 'legal_partitions': len(states), 'precision': 80,
            'minimum_four_class_omitted_mass': str(1 - best_mass),
            'optimal_legal_risk': str(optimum), 'active_candidates': candidates,
            'fallback_risk': str(fallback_risk), 'fallback_regret': str(fallback_risk - optimum)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    evidence = root / 'first-fallback-full-posterior-action-comparison-20261012.json'
    binding = json.loads(evidence.read_bytes())
    reports = [audit(root / 'full-readback-9bd5ab6dde264728ab4b4195c63c8c21' / r['case'], r['input_sha256'])
               for r in binding['reports']]
    result = {'source_sha256': sha(Path(__file__).resolve()), 'binding_sha256': sha(evidence),
              'reports': reports, 'full_F_accepted': False,
              'scope': 'Saved first-event posterior actions only; not a changed replay or interval certificate.'}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
