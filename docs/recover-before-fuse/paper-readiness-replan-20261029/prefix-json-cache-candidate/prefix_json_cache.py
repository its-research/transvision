"""Candidate parser memoization; every frozen tree and arithmetic check still runs.

The exact original JSON string is the key. Only flat integer lists are cached,
as immutable tuples, and a fresh list is returned for every call. No snapshot,
weight, target, state transition or production result is memoized.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import threading

HELPER_SHA = 'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e'


def load_binding_helper(path):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HELPER_SHA:
        raise ValueError('source-binding helper SHA differs')
    spec = importlib.util.spec_from_file_location('prefix_json_source_binding', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


class PrefixJSONCache:
    def __init__(self, original, *, max_entries=8192, max_key_chars=1024*1024, max_item_chars=4096):
        for limit in [max_entries, max_key_chars, max_item_chars]:
            if type(limit) is not int or limit < 0:
                raise ValueError('invalid internal parser cache bound')
        self.original = original
        self.max_entries, self.max_key_chars, self.max_item_chars = max_entries, max_key_chars, max_item_chars
        self._entries = OrderedDict()
        self._key_chars = 0
        self._lock = threading.RLock()
        self._hits = self._misses = self._bypasses = self._evictions = 0

    def __getattr__(self, name):
        return getattr(self.original, name)

    def loads(self, payload, *args, **kwargs):
        # Hooks, non-string input and non-default options keep stdlib behavior.
        if (type(payload) is not str or args or kwargs or not self.max_entries or
                len(payload) > min(self.max_item_chars, self.max_key_chars)):
            with self._lock:
                self._bypasses += 1
            return self.original.loads(payload, *args, **kwargs)
        with self._lock:
            cached = self._entries.get(payload)
            if cached is not None:
                self._hits += 1
                self._entries.move_to_end(payload)
                return list(cached)
            self._misses += 1
        # Parse with the original decoder; malformed input is never swallowed.
        value = self.original.loads(payload)
        if type(value) is not list or not all(type(x) is int for x in value):
            with self._lock:
                self._bypasses += 1
            return value
        frozen = tuple(value)
        with self._lock:
            if payload in self._entries:
                self._entries.move_to_end(payload)
            else:
                while self._entries and (len(self._entries) >= self.max_entries or
                                         self._key_chars + len(payload) > self.max_key_chars):
                    key, _ = self._entries.popitem(last=False)
                    self._key_chars -= len(key)
                    self._evictions += 1
                self._entries[payload] = frozen
                self._key_chars += len(payload)
        return value

    def stats(self):
        with self._lock:
            return dict(hits=self._hits, misses=self._misses, bypasses=self._bypasses,
                        evictions=self._evictions, entries=len(self._entries), key_chars=self._key_chars,
                        max_entries=self.max_entries,max_key_chars=self.max_key_chars,max_item_chars=self.max_item_chars)


@contextmanager
def installed(numeric, binding_helper, **bounds):
    binding_helper.verify_frozen_numeric(numeric)
    tree = numeric.tree_module
    if tree.ATOL != 1e-8 or tree.RTOL != 1e-8 or tree.json is not json:
        raise ValueError('frozen tree tolerance or JSON module binding differs')
    original = tree.json
    cache = PrefixJSONCache(original, **bounds)
    tree.json = cache
    try:
        yield cache
    finally:
        replaced = tree.json is not cache
        tree.json = original
        if replaced:
            raise RuntimeError('tree JSON binding changed during scoped execution')
