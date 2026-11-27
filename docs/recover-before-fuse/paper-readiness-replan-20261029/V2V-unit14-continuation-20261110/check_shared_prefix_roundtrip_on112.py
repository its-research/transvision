"""Round-trip a shared ancestry payload while retaining namespace-local references."""
import gzip
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
DB = ROOT / "committed.sqlite"
DB_SHA = "80a648fc8b1e09d54e2f6eeb9919db827dd0e046b886981139ef0c0b9b6486eb"


def records(db, component):
    return db.execute(
        f"SELECT h,parent,depth,choice,root,previous_root,jumps,sha "
        f"FROM pc{int(component)}_prefixes ORDER BY h"
    )


def members(db, component):
    return tuple(row[0] for row in db.execute(
        "SELECT global_i FROM component_members WHERE component=? ORDER BY local_i", (component,)
    ))


def write_json(stream, value):
    stream.write(json.dumps(value, separators=(",", ":")) + "\n")


def encode(db, components, directory):
    path_ids = {}
    alias_file = directory / "namespace-aliases.jsonl.gz"
    with gzip.open(alias_file, "xt", compresslevel=3) as output:
        for component in components:
            observations = members(db, component)
            local_ids = {}
            for handle, parent, depth, choice, root, previous_root, jumps, digest in records(db, component):
                if depth:
                    key = (local_ids[parent], observations[depth - 1],
                           None if choice == -1 else observations[choice], observations[root])
                    identity = path_ids.setdefault(key, len(path_ids) + 1)
                else:
                    assert (handle, parent, choice, root) == (0, None, None, None)
                    identity = 0
                local_ids[handle] = identity
                write_json(output, (component, handle, identity, previous_root, jumps.decode(), digest))
    with gzip.open(directory / "global-paths.jsonl.gz", "xt", compresslevel=3) as output:
        for key in path_ids:
            write_json(output, key)


def verify(db, components, directory):
    with gzip.open(directory / "global-paths.jsonl.gz", "rt") as stream:
        paths = [None, *(json.loads(line) for line in stream)]
    checked = 0
    with gzip.open(directory / "namespace-aliases.jsonl.gz", "rt") as stream:
        for component in components:
            local_observations = {value: index for index, value in enumerate(members(db, component))}
            local_handles = {}
            for original in records(db, component):
                owner, handle, identity, previous_root, jumps, digest = json.loads(next(stream))
                assert owner == component and identity not in local_handles
                if identity:
                    parent_id, observation, global_choice, global_root = paths[identity]
                    parent = local_handles[parent_id]
                    depth = local_observations[observation] + 1
                    choice = -1 if global_choice is None else local_observations[global_choice]
                    root = local_observations[global_root]
                else:
                    parent, depth, choice, root = None, 0, None, None
                reconstructed = (handle, parent, depth, choice, root, previous_root, jumps.encode(), digest)
                assert reconstructed == original, (component, handle)
                local_handles[identity] = handle
                checked += 1
        assert not stream.read(1), "extra alias records"
    return len(paths), checked


def main():
    with DB.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == DB_SHA
    directory = ROOT / "shared-prefix-roundtrip"
    directory.mkdir()
    db = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        components = [row[0] for row in db.execute("SELECT component FROM component_catalog ORDER BY component")]
        encode(db, components, directory)
        unique, checked = verify(db, components, directory)
    finally:
        db.close()
    assert (unique, checked) == (191503, 968753)
    output = dict(
        database_sha256=DB_SHA, components=len(components), unique_path_payloads=unique,
        namespace_rows_exactly_reconstructed=checked,
        logical_budget_charge=checked, alias_records=checked,
        production_runtime_changed=False, failed_event_executed=False,
        files={path.name: path.stat().st_size for path in directory.glob("*.gz")},
    )
    with (directory / "roundtrip.json").open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
