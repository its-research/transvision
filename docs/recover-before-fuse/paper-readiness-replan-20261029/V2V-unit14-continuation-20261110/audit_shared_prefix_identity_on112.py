"""Count identical global ancestry paths in the frozen unit 14 snapshot."""
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
DB = ROOT / "committed.sqlite"
DB_SHA = "80a648fc8b1e09d54e2f6eeb9919db827dd0e046b886981139ef0c0b9b6486eb"


def main():
    with DB.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == DB_SHA
    paths = {}
    archived_paths = set()
    active_paths = set()
    logical_rows = 0
    archived_rows = 0
    db = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        for component, live in db.execute("SELECT component,live FROM component_catalog ORDER BY component"):
            members = tuple(
                global_id for (global_id,) in db.execute(
                    "SELECT global_i FROM component_members WHERE component=? ORDER BY local_i", (component,)
                )
            )
            aliases = {}
            for handle, parent, depth, choice, root in db.execute(
                f"SELECT h,parent,depth,choice,root FROM pc{int(component)}_prefixes ORDER BY h"
            ):
                if depth == 0:
                    assert handle == 0 and parent is None
                    identity = 0
                else:
                    parent_id, parent_depth, parent_root = aliases[parent]
                    assert depth == parent_depth + 1 and depth <= len(members)
                    assert choice == -1 or 0 <= choice < depth - 1
                    assert 0 <= root < depth
                    global_choice = None if choice == -1 else members[choice]
                    global_root = members[root]
                    if choice == -1:
                        assert global_root == members[depth - 1]
                    key = (parent_id, members[depth - 1], global_choice, global_root)
                    identity = paths.setdefault(key, len(paths) + 1)
                aliases[handle] = (identity, depth, root)
                (active_paths if live else archived_paths).add(identity)
                logical_rows += 1
                archived_rows += not live
    finally:
        db.close()
    assert logical_rows == 968753 and archived_rows == 933440
    report = {
        "database_sha256": DB_SHA,
        "logical_prefix_rows": logical_rows,
        "unique_global_paths_including_root": len(paths) + 1,
        "unique_archived_global_paths": len(archived_paths),
        "unique_live_global_paths": len(active_paths),
        "paths_shared_by_live_and_archived": len(archived_paths & active_paths),
        "duplicate_path_payloads": logical_rows - len(paths) - 1,
        "scope": "Identical observation and choice ancestry only. Namespace handles, scoring revisions, weights, cache, audit and logical budget remain separate.",
        "production_or_failed_event_executed": False,
    }
    with (ROOT / "shared-prefix-identity-audit.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
