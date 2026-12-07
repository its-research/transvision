"""Independent exhaustive objectives for the finite diagnostic matching solver."""
from pathlib import Path
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import json
import random

SOURCE = Path(__file__).with_name('diagnose_protocol_witness_0001_135_geometry_20261025.py')


def brute(matrix, gt_count):
    best = None
    with localcontext() as context:
        context.prec = 80

        def visit(i, used, count, cost):
            nonlocal best
            if i == len(matrix):
                value = (-count, cost)
                if best is None or value < best:
                    best = value
                return
            visit(i+1, used, count, cost)
            for j, value in enumerate(matrix[i]):
                if value < 2 and j not in used:
                    visit(i+1, used | {j}, count+1, cost+Decimal.from_float(value))
        visit(0, set(), 0, Decimal(0))
    return best


def main():
    assert not __import__('sys').flags.optimize
    spec = importlib.util.spec_from_file_location('diagnostic_matching_control_target', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = [([], 2), ([[], []], 0), ([[2., 2.1], [3., 2.]], 2),
             ([[.1, .2], [.15, 3.]], 2), ([[.1, 1.9], [1.8, 2.1]], 2),
             ([[0., 0.], [0., 0.]], 2)]
    rng = random.Random(1337)
    for _ in range(120):
        cases.append(([[rng.choice([0., .1, .3, 1.7, 1.9, 2., 2.1]) for _ in range(3)] for _ in range(3)], 3))
    for matrix, gt_count in cases:
        pairs = module.solve(matrix, gt_count)
        with localcontext() as context:
            context.prec = 80
            actual = (-len(pairs), sum((Decimal.from_float(v) for i, j, v in pairs), Decimal(0)))
        assert actual == brute(matrix, gt_count)
    print(json.dumps(dict(exhaustive_controls_passed=len(cases), seed=1337,
                          target_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                          checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
