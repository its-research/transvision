"""Persist an inherited-chain descriptor and verify cold SQLite reopen."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from indexed_inherited_prefix_namespace import IndexedInheritedPrefixNamespace
from prototype_unit14_inherited_prefix_sql_on112 import SCHEMA
from verify_unit14_inherited_merge_prefix_on112 import (
    BOUND, DB, DB_SHA, ROOT, canonical, digest_file, explicit_chain, prefix_rows,
)

DURABLE_TABLES = """
CREATE TABLE component_prefix_inheritance(
    component INTEGER PRIMARY KEY, source_component INTEGER NOT NULL,
    terminal_handle INTEGER NOT NULL, depth INTEGER NOT NULL,
    root_digest TEXT NOT NULL, source_prefix_digest TEXT NOT NULL,
    member_prefix_digest TEXT NOT NULL, handle_order_digest TEXT NOT NULL
);
CREATE TABLE materialized_prefixes(
    h INTEGER PRIMARY KEY, parent INTEGER, depth INTEGER NOT NULL,
    choice INTEGER, root INTEGER, previous_root INTEGER,
    jumps BLOB NOT NULL, sha TEXT NOT NULL, UNIQUE(parent, choice)
);
"""

# The logical view is connection-local and rebuilt from the durable descriptor.
# A persistent table stores only the newly materialized rows.
VIEW = SCHEMA[SCHEMA.index("CREATE TEMP VIEW prefixes AS"):]
INSERT = "INSERT INTO prefixes(parent,depth,choice,root,previous_root,jumps,sha) VALUES(?,?,?,?,?,?,?)"


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load_namespace(db, component, expected_members):
    row = db.execute(
        "SELECT source_component,terminal_handle,depth,root_digest,source_prefix_digest,"
        "member_prefix_digest,handle_order_digest FROM component_prefix_inheritance WHERE component=?",
        (component,),
    ).fetchone()
    if row is None:
        raise ValueError("missing inheritance descriptor")
    source, terminal, depth, root_digest, terminal_digest, member_digest, handle_digest = row
    if type(source) is not int or source != 259 or depth < 1:
        raise ValueError("invalid source namespace")
    catalog = db.execute("SELECT live FROM component_catalog WHERE component=?", (source,)).fetchone()
    # This storage-only copy models the merge's retirement of its predecessor.
    if catalog != (0,):
        raise ValueError("inheritance source must be retired")
    actual_members = tuple(value for (value,) in db.execute(
        "SELECT global_i FROM component_members WHERE component=? AND local_i<? ORDER BY local_i",
        (source, depth),
    ))
    if len(actual_members) != depth or actual_members != expected_members[:depth] or digest(actual_members) != member_digest:
        raise ValueError("inherited member order differs")
    handles = []
    current = terminal
    for expected_depth in range(depth, -1, -1):
        prefix = db.execute(
            f"SELECT parent,depth,sha FROM pc{source}_prefixes WHERE h=?", (current,)
        ).fetchone()
        if prefix is None or prefix[1] != expected_depth:
            raise ValueError("inherited path is missing or discontinuous")
        if (expected_depth == depth and prefix[2] != terminal_digest
                or expected_depth == 0 and prefix[2] != root_digest):
            raise ValueError("inherited digest differs")
        handles.append(current)
        current = prefix[0]
    handles.reverse()
    if current is not None or digest(handles) != handle_digest:
        raise ValueError("inherited handle order differs")
    db.execute("CREATE TEMP TABLE inherited_descriptor(handles TEXT NOT NULL)")
    db.execute("INSERT INTO inherited_descriptor VALUES(?)", (canonical(handles).decode(),))
    db.execute(VIEW)
    return IndexedInheritedPrefixNamespace(db, source, handles)


def main():
    assert digest_file(DB) == DB_SHA
    bound = json.loads(BOUND.read_bytes())
    group, = bound["affected_groups"]
    original = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)
    directory = ROOT / "durable-prefix-inheritance-prototype"
    directory.mkdir()
    target = directory / "storage-only-copy.sqlite"
    try:
        small, small_path = prefix_rows(original, 250)
        old, old_path = prefix_rows(original, 259)
        old_count = original.execute("SELECT count(*) FROM observations").fetchone()[0]
        merged = tuple(sorted(old + small)) + tuple(range(old_count, old_count + group["new_observations"]))
        insertion = merged.index(small[0])
        assert insertion == 32827 and group["predecessors"] == [250, 259]
        inverse = {member: i for i, member in enumerate(merged)}
        choices = [-1] * len(merged)
        for members, chain in ((small, small_path), (old, old_path)):
            for _, _, depth, choice, *_ in chain[1:]:
                choices[inverse[members[depth - 1]]] = -1 if choice == -1 else inverse[members[choice]]
        reference = explicit_chain(choices, old_path[0][7])
        inherited = old_path[:insertion+1]
        with sqlite3.connect(target) as copy:
            original.backup(copy)
    finally:
        original.close()
    handle_order = [row[0] for row in inherited]
    desc = (
        260, 259, inherited[-1][0], insertion, inherited[0][7], inherited[-1][7],
        digest(old[:insertion]), digest(handle_order),
    )
    db = sqlite3.connect(target, isolation_level=None)
    try:
        db.executescript(DURABLE_TABLES)
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE component_catalog SET live=0 WHERE component=259 AND live=1")
        db.execute("INSERT INTO component_prefix_inheritance VALUES(?,?,?,?,?,?,?,?)", desc)
        db.executemany("INSERT INTO materialized_prefixes VALUES(?,?,?,?,?,?,?,?)", reference[insertion+1:])
        db.execute("COMMIT")
    finally:
        db.close()

    started = time.perf_counter()
    db = sqlite3.connect(target, isolation_level=None)
    try:
        # Failed probes do not install any view. The valid probe must reopen
        # the durable SQLite file without relying on process memory.
        invalid = (merged[1], merged[0], *merged[2:])
        try:
            load_namespace(db, 260, invalid)
        except ValueError as error:
            assert "member order" in str(error)
        else:
            raise AssertionError("changed member order admitted")
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE component_prefix_inheritance SET source_prefix_digest=? WHERE component=260", ("0"*64,))
        try:
            load_namespace(db, 260, merged)
        except ValueError as error:
            assert "digest" in str(error)
        else:
            raise AssertionError("changed source digest admitted")
        db.execute("ROLLBACK")
        namespace = load_namespace(db, 260, merged)
        reopen_seconds = time.perf_counter() - started
        assert db.execute("SELECT * FROM prefixes ORDER BY h").fetchall() == reference
        assert namespace.physical_rows() == 1658
        assert namespace.execute("SELECT count(*) FROM prefixes").fetchone() == (34486,)
        parent = insertion - 1
        choice = parent - 1
        root = reference[parent][4]
        branch = (parent, insertion, choice, root, parent, reference[insertion][6],
                  digest([reference[parent][7], parent, choice, root]))
        db.execute("BEGIN IMMEDIATE")
        handle = namespace.execute(INSERT, branch).lastrowid
        assert handle == len(reference) and namespace.physical_rows() == 1659
        db.execute("COMMIT")
    finally:
        db.close()

    db = sqlite3.connect(target, isolation_level=None)
    try:
        namespace = load_namespace(db, 260, merged)
        assert namespace.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone() == (handle, *branch)
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM materialized_prefixes WHERE h=?", (handle,))
        db.execute("ROLLBACK")
        assert namespace.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone() == (handle, *branch)
        assert namespace.physical_rows() == 1659
        assert namespace.execute("SELECT count(*) FROM prefixes").fetchone() == (34487,)
    finally:
        db.close()
    assert digest_file(DB) == DB_SHA
    result = dict(
        original_db_SHA256=DB_SHA, storage_fixture_SHA256=digest_file(target),
        original_logical_rows_read_back=len(reference), inherited_rows=insertion+1,
        durable_descriptor_rows=1, per_prefix_alias_rows_persisted=0,
        physical_fallback_rows=1658, inherited_path_reopen_seconds=reopen_seconds,
        mutated_member_order_and_digest_rejected=True,
        subsequent_branch_reopened_and_rollback_verified=True,
        original_database_unchanged=True, tracker_runtime_or_budget_policy_changed=False,
        production_or_model_called=False,
    )
    with (directory / "durable-inheritance-proof.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
