"""Candidate only: bound retained component kernels; never cache numerical results."""
import ast
from collections import OrderedDict
import hashlib
from pathlib import Path
import sys
import types

FROZEN_SHA = '323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
RESERVED = '_rbf_component_cache_factory'
COMPONENT_CACHE_ENTRIES = 2


class ComponentCache(OrderedDict):
    """Same LRU ordering, with eviction immediately after insertion."""
    def __init__(self, stats):
        super().__init__()
        self.stats = stats
        stats.update(insertions=0, evictions=0, hits=0, max_retained=0, limit=2)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.stats['hits'] += 1
        return value

    def __setitem__(self, key, value):
        new = key not in self
        super().__setitem__(key, value)
        if new:
            self.stats['insertions'] += 1
        while len(self) > COMPONENT_CACHE_ENTRIES:
            self.popitem(last=False)
            self.stats['evictions'] += 1
        self.stats['max_retained'] = max(self.stats['max_retained'], len(self))


def patched_tree(source, filename):
    """Replace only verify_database's outer cache constructor, then prove reversal."""
    tree = ast.parse(source, filename=filename)
    original = ast.dump(tree, include_attributes=False)
    if any(isinstance(node, ast.Name) and node.id == RESERVED for node in ast.walk(tree)):
        raise ValueError('reserved adapter name already exists')
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == 'verify_database']
    if len(functions) != 1:
        raise ValueError('unique frozen verify_database required')
    assignments = [node for node in ast.walk(functions[0]) if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'kernels' for t in node.targets)]
    if len(assignments) != 1:
        raise ValueError('unique component cache assignment required')
    assignment = assignments[0]
    if (len(assignment.targets) != 1 or not isinstance(assignment.value, ast.Call)
            or not isinstance(assignment.value.func, ast.Name)
            or assignment.value.func.id != 'OrderedDict'
            or assignment.value.args or assignment.value.keywords):
        raise ValueError('frozen cache constructor differs')
    name = assignment.value.func
    name.id = RESERVED
    compiled = compile(ast.fix_missing_locations(tree), filename, 'exec')
    name.id = 'OrderedDict'
    if ast.dump(tree, include_attributes=False) != original:
        raise ValueError('adapter does not reverse to complete original AST')
    return compiled


def load_memory_bounded_oracle(path, expected_sha256=FROZEN_SHA):
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError('assertions must remain enabled')
    path = Path(path).resolve()
    source = path.read_bytes()
    if expected_sha256 != FROZEN_SHA or hashlib.sha256(source).hexdigest() != FROZEN_SHA:
        raise ValueError('frozen oracle SHA differs')
    code = patched_tree(source, str(path))
    module = types.ModuleType('memory_bounded_frozen_oracle')
    module.__file__ = str(path)
    stats = []

    def factory():
        counters = {}
        stats.append(counters)  # Plain counters only; never retain kernels or observations.
        return ComponentCache(counters)

    module.__dict__[RESERVED] = factory
    exec(code, module.__dict__)
    if module.ATOL != 1e-8 or module.RTOL != 1e-8:
        raise ValueError('frozen tolerances differ')
    module.component_cache_counters = stats
    return module
