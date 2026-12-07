"""Small controls only: does not execute or qualify real replay."""
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

from same_state_runtime_snapshot import (
    capture, require_equal, require_branch_ownership, restore_reopened_branch,
)


class EmptyCache(OrderedDict):
    def __init__(self):
        super().__init__()
        self.counts = {}
        self.namespace_order = {}


def forest():
    return SimpleNamespace(
        meta={"n": 1}, n=1, revision=2, frontier={3}, active={4},
        prefix_count=5, suffix=np.array([1., 0.]),
        suffix_abs=np.array([1., 0.]),
    )


def branch():
    owner = forest()
    owner.db = object()
    owner.shared_cache = EmptyCache()
    owner.store = SimpleNamespace(owner=owner, db=owner.db)
    owner.cache = SimpleNamespace(shared=owner.shared_cache)
    owner.row_cache = SimpleNamespace(shared=owner.shared_cache)
    owner.kernels = {}
    for component in (8, 9):
        kernel = forest()
        kernel.db = SimpleNamespace(connection=owner.db, prefix=f"pc{component}_")
        kernel.cache = SimpleNamespace(shared=owner.shared_cache, namespace=("prefix", component))
        kernel.row_cache = SimpleNamespace(shared=owner.shared_cache, namespace=("row", component))
        owner.kernels[component] = kernel
    return owner


def rejects(call, label):
    try:
        call()
    except ValueError:
        return label
    raise AssertionError(f"did not reject {label}")


def main():
    original = branch()
    snapshot = capture(original)
    require_equal(original, snapshot)
    require_branch_ownership(original, branch())
    passed = []
    for label in ("frontier", "suffix", "kernel_order"):
        changed = branch()
        if label == "frontier":
            changed.frontier.add(6)
        elif label == "suffix":
            changed.suffix[0] = 2.
        else:
            changed.kernels = dict(reversed(list(changed.kernels.items())))
        passed.append(rejects(lambda: require_equal(changed, snapshot), label))
    for label in ("connection", "cache", "namespace", "array_view", "shared_frontier"):
        changed = branch()
        if label == "connection":
            changed.kernels[8].db.connection = original.db
        elif label == "cache":
            changed.kernels[8].cache.shared = original.shared_cache
        elif label == "namespace":
            changed.kernels[8].db.prefix = "pc9_"
        elif label == "array_view":
            changed.kernels[9].suffix_abs = original.suffix.view()
        else:
            changed.kernels[9].frontier = original.kernels[8].frontier
        passed.append(rejects(lambda: require_branch_ownership(original, changed), label))
    # Capturing must not retain the owner's mutable containers.
    for label in ("nested_meta", "nested_cache_array"):
        left, right = branch(), branch()
        if label == "nested_meta":
            shared = []
            left.meta["nested"] = {"items": shared}
            right.kernels[8].meta["nested"] = (shared,)
        else:
            array = np.arange(4.)
            left.shared_cache[("row", 8)] = {"values": array}
            right.shared_cache[("row", 9)] = (array[1:],)
        passed.append(rejects(lambda: require_branch_ownership(left, right), label))
    left, right = branch(), branch()
    left.meta["nested"] = {"items": [1, 2]}
    right.meta["nested"] = {"items": [1, 2]}
    require_branch_ownership(left, right)
    original.meta["n"] = 99
    original.frontier.add(99)
    original.suffix[0] = 99.
    require_equal(branch(), snapshot)
    source, reopened = branch(), branch()
    materialized = reopened.kernels
    reopened.kernels = {}
    def materialize(component):
        reopened.kernels[component] = materialized[component]
        return reopened.kernels[component]
    reopened._kernel = materialize
    restore_reopened_branch(source, reopened, capture(source))
    assert list(reopened.kernels) == [8, 9]
    passed.append(rejects(
        lambda: restore_reopened_branch(source, source, capture(source)),
        "source_alias",
    ))
    print({"negative_controls_passed": passed, "snapshot_isolation_passed": True,
           "synthetic_reopen_order_passed": True,
           "real_runtime_continuation_executed": False, "scientific_acceptance": False})


if __name__ == "__main__":
    main()
