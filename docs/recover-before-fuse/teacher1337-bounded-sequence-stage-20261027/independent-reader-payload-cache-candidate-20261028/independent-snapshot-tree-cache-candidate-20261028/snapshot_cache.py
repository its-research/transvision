"""Candidate bounded cache for *independently recomputed* teacher snapshots.

Only exact JSON-domain values previously validated by the frozen snapshot
function can hit. This module is preparation only; it is not installed into
any running or approved production task.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import math
import threading
from types import MappingProxyType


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
