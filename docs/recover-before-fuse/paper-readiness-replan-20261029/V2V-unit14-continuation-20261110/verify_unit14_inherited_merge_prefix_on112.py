"""Compare explicit and inherited materialization for unit 14's failed merge."""
import bisect
import hashlib
import json
from pathlib import Path
import sqlite3

ROOT = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
DB = ROOT / "committed.sqlite"
DB_SHA = "80a648fc8b1e09d54e2f6eeb9919db827dd0e046b886981139ef0c0b9b6486eb"
BOUND = ROOT / "event272-structural-bound-v2/bound.json"


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def prefix_rows(db, component):
    members = tuple(row[0] for row in db.execute(
        "SELECT global_i FROM component_members WHERE component=? ORDER BY local_i", (component,)
    ))
    assert list(members) == sorted(set(members))
    state = json.loads(db.execute(f"SELECT v FROM pc{component}_meta WHERE k='state'").fetchone()[0])
    handle = state["output"]
    path = []
    for depth in range(len(members), -1, -1):
        row = db.execute(
            f"SELECT h,parent,depth,choice,root,previous_root,jumps,sha "
            f"FROM pc{component}_prefixes WHERE h=?", (handle,),
        ).fetchone()
        assert row[2] == depth
        path.append(row)
        handle = row[1]
    assert handle is None
    return members, list(reversed(path))


def explicit_chain(choices, root_digest):
    rows = [(0, None, 0, None, None, None, b"[]", root_digest)]
    jump_lists = [()]
    last_root = {}
    for depth, choice in enumerate(choices, 1):
        parent = depth - 1
        root = parent if choice == -1 else rows[choice + 1][4]
        previous = None if choice == -1 else last_root.get(root)
        jumps = [parent]
        bit = 0
        while bit < len(jump_lists[jumps[-1]]):
            jumps.append(jump_lists[jumps[-1]][bit])
            bit += 1
        key = [rows[parent][7], parent, choice, root]
        digest = hashlib.sha256(canonical(key)).hexdigest()
        rows.append((depth, parent, depth, choice, root, previous, canonical(jumps), digest))
        jump_lists.append(tuple(jumps))
        last_root[root] = depth
    return rows


def main():
    assert digest_file(DB) == DB_SHA
    bound = json.loads(BOUND.read_bytes())
    group, = bound["affected_groups"]
    assert group == dict(predecessors=[250, 259], new_observations=128, minimum_new_prefixes=34486)
    db = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        singleton, path_small = prefix_rows(db, 250)
        old, path_old = prefix_rows(db, 259)
        old_count = db.execute("SELECT count(*) FROM observations").fetchone()[0]
    finally:
        db.close()
    assert len(singleton) == 1 and len(old) == 34356
    insertion = bisect.bisect_left(old, singleton[0])
    merged = sorted(old + singleton) + list(range(old_count, old_count + group["new_observations"]))
    assert merged[:insertion] == list(old[:insertion])
    inverse = {member: i for i, member in enumerate(merged)}
    assert len(inverse) == len(merged)
    choices = [-1] * len(merged)
    for members, chain in ((singleton, path_small), (old, path_old)):
        for row in chain[1:]:
            depth, choice = row[2:4]
            choices[inverse[members[depth - 1]]] = -1 if choice == -1 else inverse[members[choice]]
    assert path_old[0][7] == path_small[0][7]
    root_digest = hashlib.sha256(canonical(["persistent-forest-root", bound["event_id"].split(":")[1]])).hexdigest()
    assert root_digest == path_old[0][7]
    reference = explicit_chain(choices, root_digest)
    assert len(reference) == group["minimum_new_prefixes"]
    # At runtime the inherited segment is addressable by (source terminal,
    # depth). The temporary map below translates sparse old handles in the
    # stored jump table into the merged namespace's deterministic handles.
    inherited = path_old[:insertion + 1]
    source_handle_to_depth = {row[0]: row[2] for row in inherited}

    def inherited_row(depth):
        _, parent, old_depth, choice, root, previous, jumps, digest = inherited[depth]
        translate = source_handle_to_depth.__getitem__
        return (
            depth, None if parent is None else translate(parent), old_depth, choice, root,
            None if previous is None else translate(previous),
            canonical([translate(handle) for handle in json.loads(jumps)]), digest,
        )

    suffix = []

    def read_merged(handle):
        if handle < len(inherited):
            return inherited_row(handle)
        return suffix[handle - len(inherited)]

    last_root = {row[4]: row[2] for row in inherited[1:]}
    for depth in range(len(inherited), len(choices) + 1):
        choice = choices[depth - 1]
        parent = depth - 1
        root = parent if choice == -1 else read_merged(choice + 1)[4]
        previous = None if choice == -1 else last_root.get(root)
        jumps = [depth - (1 << bit) for bit in range(depth.bit_length())]
        digest = hashlib.sha256(canonical([read_merged(parent)[7], parent, choice, root])).hexdigest()
        suffix.append((depth, parent, depth, choice, root, previous, canonical(jumps), digest))
        last_root[root] = depth
    # Exercise the view over every merged prefix, including the handoff at the
    # first row containing the singleton and the last newly arrived row.
    for index, row in enumerate(reference):
        recovered = inherited_row(index) if index < len(inherited) else suffix[index - len(inherited)]
        assert row == recovered, index
    assert digest_file(DB) == DB_SHA
    initial = bound["committed_prefix_rows"]
    result = dict(
        database_sha256=DB_SHA, event_id=bound["event_id"], singleton_observation=singleton[0],
        insertion_local_index=insertion, inherited_source_component=259, inherited_prefix_records=len(inherited),
        explicit_fallback_records=len(reference), remaining_new_materialized_records=len(suffix),
        all_fields_equal_for_entire_fallback=True, old_prefix_rows_retained=initial,
        prospective_physical_prefix_records=initial + len(suffix),
        frozen_logical_prefix_records=initial + len(reference),
        original_prefix_limit=bound["original_prefix_limit"],
        allocation_counter_or_runtime_changed=False, diagnostic_or_production_executed=False,
        scope="Frozen fallback chain only. Runtime alias support, counting rule and six-check acceptance remain open.",
    )
    with (ROOT / "unit14-inherited-merge-prefix-proof-v2.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
