"""Exercise namespace reads, physical inserts and rollback for the inherited merge."""
import hashlib
import json
import sqlite3
import time

from verify_unit14_inherited_merge_prefix_on112 import (
    BOUND, DB, DB_SHA, ROOT, canonical, digest_file, explicit_chain, prefix_rows,
)

SCHEMA = """
CREATE TEMP TABLE inherited_descriptor(handles TEXT NOT NULL);
CREATE TEMP TABLE materialized_prefixes(
    h INTEGER PRIMARY KEY, parent INTEGER, depth INTEGER NOT NULL,
    choice INTEGER, root INTEGER, previous_root INTEGER,
    jumps BLOB NOT NULL, sha TEXT NOT NULL, UNIQUE(parent, choice)
);
CREATE TEMP VIEW prefixes AS
SELECT original.depth AS h, parent.depth AS parent, original.depth, original.choice,
       original.root, previous.depth AS previous_root,
       CAST((
           SELECT json_group_array(depth) FROM (
               SELECT jump.depth
               FROM json_each(CAST(original.jumps AS TEXT)) AS positions
               JOIN main.pc259_prefixes AS jump ON jump.h = positions.value
               ORDER BY CAST(positions.key AS INTEGER)
           )
       ) AS BLOB) AS jumps,
       original.sha
FROM inherited_descriptor AS descriptor
JOIN json_each(descriptor.handles) AS handles
JOIN main.pc259_prefixes AS original ON original.h = handles.value
LEFT JOIN main.pc259_prefixes AS parent ON parent.h = original.parent
LEFT JOIN main.pc259_prefixes AS previous ON previous.h = original.previous_root
UNION ALL SELECT * FROM materialized_prefixes;
"""


def insert_physical(db, row):
    # The kernel first searches the logical namespace for an existing child.
    # Only a new branch uses the physical insert and its SQLite rowid.
    existing = db.execute(
        "SELECT h FROM prefixes WHERE parent=? AND choice=?", (row[0], row[2]),
    ).fetchone()
    if existing:
        return existing[0]
    return db.execute(
        "INSERT INTO materialized_prefixes(parent,depth,choice,root,previous_root,jumps,sha) VALUES(?,?,?,?,?,?,?)",
        row,
    ).lastrowid


def main():
    assert digest_file(DB) == DB_SHA
    bound = json.loads(BOUND.read_bytes())
    group, = bound["affected_groups"]
    assert group["predecessors"] == [250, 259]
    db = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True, isolation_level=None)
    try:
        small, small_path = prefix_rows(db, 250)
        old, old_path = prefix_rows(db, 259)
        insertion = old.index(next(value for value in old if value > small[0]))
        old_count = db.execute("SELECT count(*) FROM observations").fetchone()[0]
        merged = sorted(old + small) + list(range(old_count, old_count + group["new_observations"]))
        assert len(merged) == 34485 and insertion == 32827
        inverse = {member: index for index, member in enumerate(merged)}
        choices = [-1] * len(merged)
        for members, chain in ((small, small_path), (old, old_path)):
            for _, _, depth, choice, *_ in chain[1:]:
                choices[inverse[members[depth - 1]]] = -1 if choice == -1 else inverse[members[choice]]
        reference = explicit_chain(choices, old_path[0][7])
        inherited_handles = canonical([row[0] for row in old_path[:insertion + 1]]).decode()
        db.executescript(SCHEMA)
        db.execute("BEGIN")
        db.execute("INSERT INTO inherited_descriptor VALUES (?)", (inherited_handles,))
        db.executemany("INSERT INTO materialized_prefixes VALUES (?,?,?,?,?,?,?,?)", reference[insertion+1:])
        db.execute("COMMIT")
        assert db.execute("SELECT * FROM prefixes ORDER BY h").fetchall() == reference
        assert db.execute("SELECT count(*) FROM materialized_prefixes").fetchone() == (1658,)

        for handle in (0, 1, insertion, insertion + 1, len(reference)-1):
            assert db.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone() == reference[handle]
        for handle in (0, insertion - 1, insertion, len(reference)-2):
            choice = reference[handle+1][3]
            assert db.execute("SELECT h FROM prefixes WHERE parent=? AND choice=?", (handle, choice)).fetchone() == (handle+1,)
            assert db.execute("SELECT 1 FROM prefixes WHERE parent=? AND choice=?", (handle, -2)).fetchone() is None

        started = time.perf_counter()
        for handle in range(1, 33):
            assert db.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone() == reference[handle]
        point_read_seconds = time.perf_counter() - started

        # Storage-only transaction: reuse an existing child, then insert a
        # different child and roll it back. No model or scoring is exercised.
        db.execute("BEGIN")
        existing = reference[insertion]
        assert insert_physical(db, existing[1:]) == existing[0]
        parent = insertion - 1
        choice = parent - 1
        assert choice != existing[3]
        root = reference[parent][4]
        digest = hashlib.sha256(canonical([reference[parent][7], parent, choice, root])).hexdigest()
        branch = (parent, insertion, choice, root, parent, existing[6], digest)
        handle = insert_physical(db, branch)
        assert handle == len(reference)
        assert db.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone() == (handle, *branch)
        assert db.execute("SELECT count(*) FROM materialized_prefixes").fetchone() == (1659,)

        # The synthetic branch has a previous-root link into inherited history.
        observed = db.execute("""
            WITH RECURSIVE chain(h) AS (
                SELECT ? UNION ALL
                SELECT p.previous_root FROM prefixes p JOIN chain c ON p.h=c.h
                WHERE p.previous_root IS NOT NULL
            )
            SELECT p.h,p.depth,p.root FROM chain c JOIN prefixes p ON p.h=c.h
            ORDER BY p.depth DESC
        """, (handle,)).fetchall()
        expected = [(handle, insertion, root)]
        head = parent
        while head is not None:
            row = reference[head]
            expected.append((row[0], row[2], row[4]))
            head = row[5]
        assert observed == expected
        db.execute("ROLLBACK")
        assert db.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone() is None
        assert db.execute("SELECT count(*) FROM materialized_prefixes").fetchone() == (1658,)
    finally:
        db.close()
    assert digest_file(DB) == DB_SHA
    report = dict(
        database_sha256=DB_SHA, inherited_descriptor_bytes=len(inherited_handles.encode()),
        inherited_records=insertion+1, new_physical_records=1658, explicit_records_verified=len(reference),
        point_reads_and_parent_choice_lookup_passed=True,
        previous_root_query_crossed_inherited_boundary=True,
        insert_rowid_and_rollback_passed=True,
        isolated_sql_view_32_point_read_seconds=point_read_seconds,
        preserved_existing_rows=bound["committed_prefix_rows"],
        prospective_physical_records=bound["committed_prefix_rows"]+1658,
        frozen_logical_records=bound["minimum_preallocation_prefix_rows"],
        production_budget_policy_changed=False, model_or_replay_executed=False,
    )
    with (ROOT / "unit14-inherited-prefix-sql-prototype.json").open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
