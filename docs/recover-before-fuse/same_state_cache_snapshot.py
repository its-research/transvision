"""Diagnostic-only preservation of the frozen runtime's shared LRU.

This is not a database migration or scientific acceptance. Call capture before
closing the source tracker, and restore only on an independently opened copy.
"""
from collections import OrderedDict
from copy import deepcopy


def capture(cache):
    snapshot = deepcopy({
        "items": list(cache.items()),
        "counts": dict(cache.counts),
        "namespace_order": [
            (namespace, list(order))
            for namespace, order in cache.namespace_order.items()
        ],
    })
    _validate(snapshot)
    return snapshot


def _validate(snapshot):
    keys = [key for key, _ in snapshot["items"]]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate global cache key")
    namespaces = snapshot["namespace_order"]
    if len(namespaces) != len({namespace for namespace, _ in namespaces}):
        raise ValueError("duplicate namespace")
    indexed = []
    counts = {}
    for namespace, order in namespaces:
        if not order or any(key[0] != namespace for key in order):
            raise ValueError("invalid namespace index")
        counts[namespace] = len(order)
        indexed.extend(order)
    if len(indexed) != len(set(indexed)) or set(indexed) != set(keys):
        raise ValueError("namespace index differs from global cache")
    if counts != snapshot["counts"]:
        raise ValueError("namespace counts differ")


def restore(cache, snapshot):
    _validate(snapshot)
    # Copy again so neither branch shares mutable values with the snapshot.
    isolated = deepcopy(snapshot)
    cache.clear()
    for key, value in isolated["items"]:
        cache[key] = value
    # Global order alone does not encode per-namespace eviction order.
    cache.namespace_order = {
        namespace: OrderedDict((key, None) for key in order)
        for namespace, order in isolated["namespace_order"]
    }
    cache.counts = dict(isolated["counts"])
    if capture(cache) != isolated:
        raise ValueError("cache restoration differs")
