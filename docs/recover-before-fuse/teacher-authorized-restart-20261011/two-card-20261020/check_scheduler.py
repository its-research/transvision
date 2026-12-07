"""Exercise the candidate's actual scheduling AST with fake processes, no GPU work."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).parent
source = root / 'teacher3407-two-card-candidate.py'
tree = ast.parse(source.read_text())
work = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'work')
original = ast.parse((root.parent / 'teacher-original-producer-readback-20261020.py').read_text())
old_work = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == 'work')
# Normalize only device selection and the added physical-device receipt field.
work.args.args.pop()
class Normalize(ast.NodeTransformer):
    def visit_Name(self, node):
        if node.id == 'physical_device':
            node.id = 'rank'
        return node
    def visit_Dict(self, node):
        pairs = [(k, v) for k, v in zip(node.keys, node.values)
                 if not (isinstance(k, ast.Constant) and k.value == 'physical_device')]
        node.keys, node.values = map(list, zip(*pairs)) if pairs else ([], [])
        return self.generic_visit(node)
assert ast.dump(Normalize().visit(work)) == ast.dump(old_work), 'Unexpected computation change'
main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
loop = next(n for n in ast.walk(main) if isinstance(n, ast.For)
            and isinstance(n.target, ast.Name) and n.target.id == 'wave_start')
code = compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])), '<actual-wave-loop>', 'exec')
results = []
for fail_rank in (None, 0, 1, 2, 3):
    started, processes = [], []
    class Process:
        alive = True
        def is_alive(self): return self.alive
        def terminate(self): self.alive = False
        def kill(self): self.alive = False
        def join(self, timeout): pass
    class Context:
        def __init__(self, rank):
            self.rank = rank
            self.processes = [Process()]
            processes.extend(self.processes)
        def join(self, timeout):
            if self.rank == fail_rank: raise RuntimeError('injected rank failure')
            self.processes[0].alive = False
            return True
    def start(torch, rank, base, plan, device):
        assert not any(p.alive for p in processes) if rank % 2 == 0 else True
        started.append((rank, device))
        return Context(rank)
    failed = False
    try:
        exec(code, dict(plan={'world_size': 4}, torch=None, base=None,
                        start_logical_rank=start, time=SimpleNamespace(sleep=lambda _: None)))
    except RuntimeError:
        failed = True
    assert failed == (fail_rank is not None)
    expected = [(0, 0), (1, 1)] if fail_rank in (0, 1) else [(0, 0), (1, 1), (2, 0), (3, 1)]
    assert started == expected and not any(p.alive for p in processes)
    results.append({'failure_rank': fail_rank, 'started': started, 'passed': True})
report = {'candidate_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
          'work_function_matches_original_except_device_and_receipt_field': True,
          'actual_scheduler_AST_mock_checks': results, 'real_GPU_validation': False,
          'scientific_acceptance': False}
(root / 'scheduler-checks.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
