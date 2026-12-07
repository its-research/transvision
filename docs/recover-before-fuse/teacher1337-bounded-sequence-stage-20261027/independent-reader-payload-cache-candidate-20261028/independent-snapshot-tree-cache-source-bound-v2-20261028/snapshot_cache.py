"""Candidate bounded cache for *independently recomputed* teacher snapshots.

Only exact JSON-domain values previously validated by the frozen snapshot
function can hit. This module is preparation only; it is not installed into
any running or approved production task.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import threading
from types import CodeType, MappingProxyType

NUMERIC_SHA = '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
TREE_SHA = '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'


def _source_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_code(path, filename, names):
    # Do not inherit this candidate module's future-annotations flag; the
    # frozen source is compiled in its own module context with assertions on.
    code = compile(path.read_text(), filename, 'exec', dont_inherit=True, optimize=0)
    for name in names:
        matches = [x for x in code.co_consts if isinstance(x, CodeType) and x.co_name == name]
        if len(matches) != 1:
            raise ValueError('frozen function source is ambiguous')
        code = matches[0]
    return code


def _code_signature(code):
    def constant(value):
        if isinstance(value, CodeType):
            return ('code', _code_signature(value))
        if type(value) is tuple:
            return ('tuple', tuple(constant(x) for x in value))
        if type(value) is frozenset:
            return ('frozenset', tuple(sorted((constant(x) for x in value), key=repr)))
        return (type(value).__qualname__, repr(value))
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_nlocals, code.co_stacksize, code.co_flags, code.co_code,
            tuple(constant(x) for x in code.co_consts), code.co_names, code.co_varnames,
            code.co_freevars, code.co_cellvars, code.co_filename, code.co_firstlineno,
            code.co_linetable, code.co_exceptiontable)


def _bound_function(function, path, names):
    if Path(function.__code__.co_filename).resolve() != path.resolve():
        raise ValueError('frozen function filename differs')
    expected = _source_code(path, function.__code__.co_filename, names)
    # marshal's reference/interning encoding can differ even when code object
    # semantics match; compare all executable fields and nested constants.
    if _code_signature(function.__code__) != _code_signature(expected):
        raise ValueError('frozen function runtime code differs')


def verify_frozen_numeric(numeric):
    """Bind both source bytes and active snapshot/tree implementations."""
    numeric_path = Path(numeric.__file__).resolve()
    tree_path = Path(numeric.tree_module.__file__).resolve()
    if _source_sha(numeric_path) != NUMERIC_SHA or _source_sha(tree_path) != TREE_SHA:
        raise ValueError('frozen independent source SHA differs')
    if numeric.ATOL != 1e-8 or numeric.RTOL != 1e-8:
        raise ValueError('frozen numerical tolerance differs')
    if numeric.RootTree is not numeric.tree_module.IndependentRootTree:
        raise ValueError('independent tree binding differs')
    _bound_function(numeric.snapshot, numeric_path, ('snapshot',))
    _bound_function(numeric.canonical, numeric_path, ('canonical',))
    for name in ('__init__', '_verify', 'ancestor', 'cut', 'upper'):
        _bound_function(getattr(numeric.RootTree, name), tree_path, ('IndependentRootTree', name))


def require_json_domain(value):
    """Reject tuple/list or other Python-only canonicalization ambiguities."""
    pending, seen = [value], set()
    while pending:
        current = pending.pop()
        if type(current) is dict:
            if id(current) in seen:
                continue
            seen.add(id(current))
            if not all(type(k) is str for k in current):
                raise TypeError('snapshot JSON object requires string keys')
            pending.extend(current.values())
        elif type(current) is list:
            if id(current) in seen:
                continue
            seen.add(id(current))
            pending.extend(current)
        elif current is None or type(current) in (str, bool, int):
            continue
        elif type(current) is float and math.isfinite(current):
            continue
        else:
            raise TypeError('snapshot cache accepts JSON-domain values only')


class FrozenSnapshot:
    """Read-only copy of the frozen RootTree data and its original methods."""
    __slots__ = ('p', 'weights', 'allowed', 'enter', 'exit', 'children',
                 'slots', 'factors', 'row_lse', '_root_type', '_sealed')

    def __init__(self, tree):
        self._root_type = type(tree)
        self.p = MappingProxyType(dict(tree.p))
        self.weights = MappingProxyType(dict(tree.weights))
        self.allowed = MappingProxyType({k: tuple(v) for k, v in tree.allowed.items()})
        self.enter = MappingProxyType(dict(tree.enter))
        self.exit = MappingProxyType(dict(tree.exit))
        self.children = MappingProxyType({k: tuple(v) for k, v in tree.children.items()})
        self.slots = tuple(tuple(row) for row in tree.slots)
        self.factors = tuple(tuple(tuple(pair) for pair in row) for row in tree.factors)
        self.row_lse = tuple(tree.row_lse)
        self._sealed = True

    def __setattr__(self, name, value):
        if getattr(self, '_sealed', False):
            raise AttributeError('validated cached snapshot is immutable')
        object.__setattr__(self, name, value)

    def ancestor(self, a, b):
        return self._root_type.ancestor(self, a, b)

    def upper(self, handle, n):
        return self._root_type.upper(self, handle, n)

    def cut(self, active, frontier, n):
        return self._root_type.cut(self, active, frontier, n)


class SnapshotCache:
    def __init__(self, numeric, original, *, max_entries=2, max_key_bytes=4 * 1024**2):
        if type(max_entries) is not int or max_entries < 0 or type(max_key_bytes) is not int or max_key_bytes < 0:
            raise ValueError('invalid internal snapshot cache size')
        self.numeric, self.original = numeric, original
        self.max_entries, self.max_key_bytes = max_entries, max_key_bytes
        self.entries = OrderedDict()
        self.key_bytes = 0
        self.hits = self.misses = self.bypasses = self.evictions = 0
        self.lock = threading.RLock()

    def snapshot(self, value):
        # canonical() rejects circular/non-finite input; exact bytes, not only
        # a digest, determine equality. The domain check prevents tuple/list
        # and non-string-key objects from sharing a JSON encoding.
        key = self.numeric.canonical(value)
        require_json_domain(value)
        with self.lock:
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                return self.entries[key]
            self.misses += 1
            tree = self.original(value)
            if type(tree) is not self.numeric.RootTree:
                raise TypeError('frozen snapshot returned an unexpected tree type')
            if not self.max_entries or len(key) > self.max_key_bytes:
                self.bypasses += 1
                return tree
            view = FrozenSnapshot(tree)
            while self.entries and (len(self.entries) >= self.max_entries or self.key_bytes + len(key) > self.max_key_bytes):
                old, _ = self.entries.popitem(last=False)
                self.key_bytes -= len(old)
                self.evictions += 1
            self.entries[key] = view
            self.key_bytes += len(key)
            return view

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, bypasses=self.bypasses,
                    evictions=self.evictions, entries=len(self.entries), key_bytes=self.key_bytes,
                    max_entries=self.max_entries, max_key_bytes=self.max_key_bytes)


@contextmanager
def installed(numeric, *, max_entries=2, max_key_bytes=4 * 1024**2):
    verify_frozen_numeric(numeric)
    original = numeric.snapshot
    cache = SnapshotCache(numeric, original, max_entries=max_entries, max_key_bytes=max_key_bytes)
    replacement = cache.snapshot
    numeric.snapshot = replacement
    try:
        yield cache
    finally:
        changed = numeric.snapshot is not replacement
        numeric.snapshot = original
        if changed:
            raise RuntimeError('snapshot hook changed during scoped execution')
