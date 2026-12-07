"""Diagnostic state comparison before an authorized same-state continuation.

Does not open databases, restore state, or execute replay.
"""
from copy import deepcopy
from dataclasses import fields, is_dataclass

import numpy as np

from same_state_cache_snapshot import capture as capture_cache
from same_state_cache_snapshot import restore as restore_cache


def _array_bytes(value):
    return {
        "dtype": value.dtype.str,
        "shape": tuple(value.shape),
        "bytes": value.tobytes(order="C"),
    }


def _forest_state(forest):
    return deepcopy({
        "meta": forest.meta,
        "n": forest.n,
        "revision": forest.revision,
        "frontier": forest.frontier,
        "active": forest.active,
        "prefix_count": forest.prefix_count,
        "suffix": _array_bytes(forest.suffix),
        "suffix_abs": _array_bytes(forest.suffix_abs),
    })


def capture(owner):
    """Capture before close; kernel ordering affects later cache population."""
    return {
        "owner": _forest_state(owner),
        "kernels": [(key, _forest_state(kernel))
                    for key, kernel in owner.kernels.items()],
        "shared_cache": capture_cache(owner.shared_cache),
    }


def require_equal(owner, snapshot):
    """Reject reconstructed state differences before any continuation step."""
    actual = capture(owner)
    for field in ("owner", "kernels", "shared_cache"):
        if actual[field] != snapshot[field]:
            raise ValueError(f"runtime snapshot differs: {field}")


def require_branch_ownership(left, right):
    """Check connection/cache routing; does not prove all nested-value isolation."""
    for field in ("db", "store", "kernels", "shared_cache", "cache", "row_cache"):
        if getattr(left, field) is getattr(right, field):
            raise ValueError(f"branches share {field}")
    for owner in (left, right):
        if owner.store.owner is not owner or owner.store.db is not owner.db:
            raise ValueError("store belongs to another owner")
        for view in (owner.cache, owner.row_cache):
            if view.shared is not owner.shared_cache:
                raise ValueError("owner cache belongs to another branch")
        for component, kernel in owner.kernels.items():
            if kernel.db.connection is not owner.db:
                raise ValueError("kernel connection belongs to another branch")
            if kernel.db.prefix != f"pc{component}_":
                raise ValueError("kernel component namespace differs")
            for view, namespace in (
                (kernel.cache, ("prefix", component)),
                (kernel.row_cache, ("row", component)),
            ):
                if view.shared is not owner.shared_cache or view.namespace != namespace:
                    raise ValueError("kernel cache routing differs")
    # Different ndarray objects can still alias the same underlying buffer.
    left_forests = [left, *left.kernels.values()]
    right_forests = [right, *right.kernels.values()]
    for first in left_forests:
        for second in right_forests:
            for field in ("meta", "frontier", "active"):
                if getattr(first, field) is getattr(second, field):
                    raise ValueError(f"branches share forest {field}")
            for first_name in ("suffix", "suffix_abs"):
                for second_name in ("suffix", "suffix_abs"):
                    if np.shares_memory(getattr(first, first_name), getattr(second, second_name)):
                        raise ValueError("branches share suffix memory")
    require_nested_isolation(left, right)


def require_nested_isolation(left, right):
    """Reject shared mutable state, including arrays nested inside cache values."""
    def collect(owner):
        mutable, arrays, visited = set(), [], set()

        def visit(value):
            if value is None or type(value) in (bool, int, float, str, bytes):
                return
            if id(value) in visited:
                return
            visited.add(id(value))
            if isinstance(value, np.ndarray):
                mutable.add(id(value))
                arrays.append(value)
                if value.dtype.hasobject:
                    for item in value.flat:
                        visit(item)
            elif isinstance(value, dict):
                mutable.add(id(value))
                for key, item in value.items():
                    visit(key)
                    visit(item)
            elif isinstance(value, (list, set, tuple, frozenset)):
                if isinstance(value, (list, set)):
                    mutable.add(id(value))
                for item in value:
                    visit(item)
            elif is_dataclass(value) and not isinstance(value, type):
                if not value.__dataclass_params__.frozen:
                    mutable.add(id(value))
                for field in fields(value):
                    visit(getattr(value, field.name))
            else:
                raise ValueError(f"unsupported nested runtime value: {type(value).__name__}")

        for forest in [owner, *owner.kernels.values()]:
            for name in ("meta", "frontier", "active", "suffix", "suffix_abs"):
                visit(getattr(forest, name))
        visit(owner.shared_cache)
        visit(owner.shared_cache.counts)
        visit(owner.shared_cache.namespace_order)
        return mutable, arrays

    left_ids, left_arrays = collect(left)
    right_ids, right_arrays = collect(right)
    if left_ids & right_ids:
        raise ValueError("branches share nested mutable state")
    if any(np.shares_memory(a, b) for a in left_arrays for b in right_arrays):
        raise ValueError("branches share nested array memory")


def restore_reopened_branch(source, reopened, snapshot):
    """Prepare an independently opened DB copy while source remains alive.

    Caller must first prove DB byte identity and original source/config identity.
    A sealed DB alone cannot supply the required pre-close runtime snapshot.
    This function never steps, closes, or modifies the source tracker.
    """
    if source is reopened or source.db is reopened.db:
        raise ValueError("independently opened branch required")
    if reopened.kernels:
        raise ValueError("reopened branch already has materialized kernels")
    require_equal(source, snapshot)
    require_branch_ownership(source, reopened)
    for component, _ in snapshot["kernels"]:
        reopened._kernel(component)
    # Opening kernels populates caches; restore recency only after all opens.
    restore_cache(reopened.shared_cache, snapshot["shared_cache"])
    require_equal(reopened, snapshot)
    require_equal(source, snapshot)
    require_branch_ownership(source, reopened)
