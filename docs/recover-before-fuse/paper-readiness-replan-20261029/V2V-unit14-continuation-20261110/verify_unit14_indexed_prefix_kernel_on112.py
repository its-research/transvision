"""Run the exact frozen prefix, ancestor and child methods on the indexed adapter."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
import types

from indexed_inherited_prefix_namespace import IndexedInheritedPrefixNamespace
from prototype_unit14_inherited_prefix_sql_on112 import SCHEMA
from verify_unit14_inherited_merge_prefix_on112 import (
    BOUND, DB, DB_SHA, ROOT, canonical, digest_file, explicit_chain, prefix_rows,
)

RUNTIME = ROOT / "event272-structural-bound-v2/runtime"


def frozen_kernel():
    names = ("persistent_forest.py", "persistent_component_store.py")
    manifest = json.loads((ROOT / "actual-production-runtime-manifest").read_bytes())
    for name in names:
        path = f"transvision/models/event_track_v2x/{name}"
        pin = manifest["sources"][path]
        assert (RUNTIME / path).stat().st_size == pin["bytes"] and digest_file(RUNTIME / path) == pin["sha256"]
    for name in ("transvision", "transvision.models", "transvision.models.event_track_v2x"):
        package = types.ModuleType(name)
        package.__path__ = [str(RUNTIME.joinpath(*name.split(".")))]
        sys.modules[name] = package
    from transvision.models.event_track_v2x.persistent_component_store import _RootPartitionKernel
    return _RootPartitionKernel


def main():
    assert digest_file(DB) == DB_SHA
    bound = json.loads(BOUND.read_bytes())
    group, = bound["affected_groups"]
    db = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True, isolation_level=None)
    try:
        small, small_path = prefix_rows(db, 250)
        old, old_path = prefix_rows(db, 259)
        old_count = db.execute("SELECT count(*) FROM observations").fetchone()[0]
        merged = sorted(old + small) + list(range(old_count, old_count + group["new_observations"]))
        insertion = merged.index(small[0])
        assert insertion == 32827 and group["predecessors"] == [250, 259]
        inverse = {member: i for i, member in enumerate(merged)}
        choices = [-1] * len(merged)
        for members, chain in ((small, small_path), (old, old_path)):
            for _, _, depth, choice, *_ in chain[1:]:
                choices[inverse[members[depth - 1]]] = -1 if choice == -1 else inverse[members[choice]]
        explicit = explicit_chain(choices, old_path[0][7])
        handles = [row[0] for row in old_path[:insertion+1]]
        db.executescript(SCHEMA)
        db.execute("INSERT INTO inherited_descriptor VALUES (?)", (canonical(handles).decode(),))
        db.executemany("INSERT INTO materialized_prefixes VALUES (?,?,?,?,?,?,?,?)", explicit[insertion+1:])
        adapter = IndexedInheritedPrefixNamespace(db, 259, handles)
        for index, expected in enumerate(explicit):
            assert adapter.execute("SELECT * FROM prefixes WHERE h=?", (index,)).fetchone() == expected
        for index, expected in enumerate(explicit[1:]):
            choice = expected[3]
            assert adapter.execute("SELECT h FROM prefixes WHERE parent=? AND choice=?", (index, choice)).fetchone() == (index+1,)
            assert adapter.execute("SELECT 1 FROM prefixes WHERE parent=? AND choice=?", (index, choice)).fetchone() == (1,)
        sample = [1 + i * 997 for i in range(32)]
        began = time.perf_counter()
        for index in sample:
            assert db.execute("SELECT * FROM prefixes WHERE h=?", (index,)).fetchone() == explicit[index]
        scanning_seconds = time.perf_counter() - began
        began = time.perf_counter()
        for index in sample:
            assert adapter.execute("SELECT * FROM prefixes WHERE h=?", (index,)).fetchone() == explicit[index]
        indexed_seconds = time.perf_counter() - began

        kernel_type = frozen_kernel()
        kernel = kernel_type.__new__(kernel_type)
        kernel.db = adapter
        kernel.cache = OrderedDict()
        kernel.config = types.SimpleNamespace(prefix_cache_entries=4096, max_prefix_nodes=500000)
        kernel.prefix_count = adapter.execute("SELECT count(*) FROM prefixes").fetchone()[0]
        for parent, ancestor in [(34485, 0), (34485, 32827), (32827, 24000), (5, 4)]:
            assert kernel.ancestor(parent, ancestor) == ancestor
        db.execute("BEGIN")
        expected = explicit[insertion]
        assert kernel._child(expected[1], expected[3]) == insertion
        parent = insertion - 1
        choice = parent - 1
        assert choice != expected[3]
        handle = kernel._child(parent, choice)
        assert handle == len(explicit) and adapter.physical_rows() == 1659
        prefix = kernel._prefix(handle)
        assert (prefix.parent_handle, prefix.depth, prefix.choice, prefix.root) == (
            parent, insertion, choice, explicit[parent][4],
        )
        assert kernel.ancestor(handle, 0) == 0 and kernel.ancestor(handle, parent) == parent
        assert kernel._child(parent, choice) == handle
        assert adapter.execute("SELECT count(*) FROM prefixes").fetchone() == (34487,)
        db.execute("ROLLBACK")
        kernel.cache.clear()
        assert adapter.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone() is None
        assert adapter.physical_rows() == 1658
        assert adapter.execute("SELECT count(*) FROM prefixes").fetchone() == (34486,)
    finally:
        db.close()
    assert digest_file(DB) == DB_SHA
    report = dict(
        database_sha256=DB_SHA, logical_rows_verified=len(explicit),
        parent_choice_pairs_verified=len(explicit)-1,
        frozen_kernel_prefix_ancestor_and_child_exercised=True,
        physical_insertion_and_rollback_verified=True,
        sample_point_reads=len(sample), scan_seconds=scanning_seconds,
        indexed_seconds=indexed_seconds, speedup_ratio=scanning_seconds/indexed_seconds,
        model_executed=False, production_runtime_changed=False,
        budget_counter_policy_changed=False,
    )
    with (ROOT / "unit14-indexed-prefix-kernel-proof.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
