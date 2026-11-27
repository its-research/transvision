"""Unqualified immutable-byte witness cache. No experiment or numeric dispatch.

Cache lifetime is one independently admitted read-only database/worker. Numeric
results and mutable parsed dictionaries are never cached. Callers still own
whole-file SHA admission, source pins, final stability, and complete coverage.
"""
from collections import OrderedDict
import hashlib
import json
import time


def require(value, message):
    if not value:
        raise ValueError(message)


class WitnessCache:
    def __init__(self, *, sequence, identity, expected_identity, load_bytes,
                 canonical, capacity_bytes):
        require(type(sequence) is str and len(sequence) == 4 and sequence.isdigit(),
                'explicit sequence')
        require(type(capacity_bytes) is int and capacity_bytes > 0, 'positive cache capacity')
        self.sequence = sequence
        self.identity = identity
        self.expected_identity = expected_identity
        self.load_bytes = load_bytes
        self.canonical = canonical
        self.capacity = capacity_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.poisoned = False
        self.stats = dict(calls=0, hits=0, misses=0, evictions=0,
                          load_wall_seconds=0., validation_wall_seconds=0.,
                          parse_wall_seconds=0.)
        self.stable()

    def stable(self):
        require(not self.poisoned, 'cache failed previously')
        require(self.identity() == self.expected_identity, 'admitted database changed')

    def get(self, key, references):
        try:
            self.stable()
            require(type(key) is str and len(key) == 64 and
                    all(c in '0123456789abcdef' for c in key), 'SHA256 key')
            require(type(references) is set, 'per-candidate reference set')
            self.stats['calls'] += 1
            if key in self.entries:
                self.stats['hits'] += 1
                raw = self.entries.pop(key)
                self.entries[key] = raw
            else:
                self.stats['misses'] += 1
                started = time.perf_counter()
                raw, expected_bytes = self.load_bytes(key)
                self.stats['load_wall_seconds'] += time.perf_counter() - started
                started = time.perf_counter()
                require(type(raw) is bytes and type(expected_bytes) is int and
                        len(raw) == expected_bytes, 'complete immutable raw witness')
                require(hashlib.sha256(raw).hexdigest() == key, 'full raw witness SHA')
                value = json.loads(raw)
                require(self.canonical(value) == raw, 'canonical original witness')
                require(value['sequence_id'] == self.sequence, 'same-sequence witness')
                self.stats['validation_wall_seconds'] += time.perf_counter() - started
                self.stable()
                if len(raw) <= self.capacity:
                    while self.bytes + len(raw) > self.capacity:
                        _, removed = self.entries.popitem(last=False)
                        self.bytes -= len(removed)
                        self.stats['evictions'] += 1
                    self.entries[key] = raw
                    self.bytes += len(raw)
            # Every caller gets a fresh object, including on the first access.
            # A numerical routine cannot contaminate a later witness read.
            started = time.perf_counter()
            value = json.loads(raw)
            self.stats['parse_wall_seconds'] += time.perf_counter() - started
            self.stable()
            references.add(key)
            return value
        except BaseException:
            self.poisoned = True
            raise

    def observation(self):
        self.stable()
        return dict(self.stats, cached_bytes=self.bytes, cached_entries=len(self.entries),
                    numeric_results_cached=False, complete_scientific_acceptance=False)
