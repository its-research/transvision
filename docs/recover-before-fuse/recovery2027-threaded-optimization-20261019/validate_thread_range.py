"""Extended thread-range synthetic check; does not replace Linux/real-event qualification."""
import ast
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import heapq

from threaded_factors import ThreadedRestrictedFactors

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x'
if len(sys.argv) > 2:
    SOURCE = Path(sys.argv[2]).resolve()


def extract(filename, names, namespace):
    tree = ast.parse((SOURCE / filename).read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, 'exec'), namespace)


ns = dict(dataclass=dataclass, math=math, heapq=heapq)
extract('identity_forest.py', ['IdentityNode', 'ForestFactors'], ns)
extract('recovery_off_tracking.py', ['HistoryRestriction', 'RestrictedFactors'], ns)
extract('paper_decision.py', ['conditional_action'], ns)
Node, Factors, Restriction, Restricted, search = [ns[k] for k in
    ('IdentityNode', 'ForestFactors', 'HistoryRestriction', 'RestrictedFactors', 'conditional_action')]
library = Path(sys.argv[1]).resolve()
checks = 0
class Traced:
    def __init__(self, factors):
        self.factors, self.nodes, self.expansions = factors, factors.nodes, []
    def roots(self, prefix):
        return self.factors.roots(prefix)
    def children(self, prefix):
        result = self.factors.children(prefix)
        self.expansions.append((prefix, result))
        return result

for seed in (1337, 2027, 3407):
    rng = random.Random(seed)
    for case in range(12):
        n = 5
        nodes = tuple(Node(str(i), i % 2, i, i, str(i if case % 2 else i % 3)) for i in range(n))
        factors = Factors(nodes, tuple(tuple((p, 0.) for p in range(-1, i)) for i in range(n)))
        legal = []
        for path in itertools.product(*(range(-1, i) for i in range(n))):
            try: legal.append((path, factors.roots(path)))
            except ValueError: pass
        variants = tuple(sorted(set(roots[:3] for _, roots in rng.sample(legal, min(4, len(legal))))))
        clauses = [((0, 1, 2), variants)]
        if case % 3 == 0:
            clauses.append(((3, 4), ((3, 3), (3, 4))))
        if case % 3 == 1:
            clauses = []
        original = Restricted(factors, Restriction(clauses))
        support = [p for p, roots in legal if original.restriction.allows(roots)]
        active = tuple(rng.sample(support, min(4, len(support))))
        logs = tuple(rng.uniform(-5, 2) for _ in active)
        for threads in (1, 2, 4, 8, 16, 32, 64):
            candidate = ThreadedRestrictedFactors(original, library, threads)
            todo = [()]
            while todo:
                prefix = todo.pop()
                a, b = original.children(prefix), candidate.children(prefix)
                assert a == b
                for child in b: assert original.roots(child) == candidate.roots(child)
                todo.extend(a)
                checks += 1
            for budget, limit in ((0, 1), (1, 1), (1, 100), (8, 3), (4096, 8192)):
                args = dict(budget=budget, frontier_limit=limit)
                indices = () if case == 11 else tuple(range(case % 3, n))
                left, right = Traced(original), Traced(candidate)
                assert search(left, active, logs, indices, **args) == search(right, active, logs, indices, **args)
                assert left.expansions == right.expansions
                checks += 1

# A long historical clause and many original supported parents. This measures
# the isolated children hot path, not complete event/replay acceleration.
n = 2049
nodes = tuple(Node(str(i), i % 2, i, i, str(i)) for i in range(n))
rows = tuple(((-1, 0.),) for _ in range(n-1)) + (tuple((p, 0.) for p in [-1, *range(256)]),)
factors = Factors(nodes, rows)
original = Restricted(factors, Restriction([(tuple(range(n-1)), (tuple(range(n-1)),))]))
prefix = (-1,) * (n-1)
expected = original.children(prefix)
bench = {}
for label, obj in [('frozen', original), *[(str(t)+'_threads', ThreadedRestrictedFactors(original, library, t)) for t in (1, 2, 4, 8, 16, 32, 64)]]:
    samples = []
    for _ in range(3):
        start = time.perf_counter(); actual = obj.children(prefix)
        samples.append(time.perf_counter()-start)
        assert actual == expected
        for child in actual: assert obj.roots(child) == original.roots(child)
    bench[label] = dict(seconds=samples, median_seconds=statistics.median(samples),
                       native_workers=getattr(obj, 'max_native_workers', 0))
result = dict(passed=True, parity_checks=checks, benchmark=bench,
              source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             [SOURCE/'identity_forest.py',SOURCE/'paper_decision.py',SOURCE/'recovery_off_tracking.py']},
              candidate_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [HERE/'restricted_children.cpp',HERE/'threaded_factors.py',Path(__file__)]},
              library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
              scope='local synthetic ordered-child/root and exact search-result parity; isolated hot-path timings',
              full_replay_accepted=False, Linux_runtime_qualified=False)
(HERE/'local-thread-range-validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
