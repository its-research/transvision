"""Independently verify the one-event physical-budget diagnostic on read-only SQLite."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sqlite3

POLICY = "materialized_prefix_records_v1"
SCHEMA = "persistent_exclusive_completion_component_identity_physical_prefix_v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_readonly(path):
    path = path.resolve(strict=True)
    assert not any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)


def exact_prefix(before, after, query, parameters=()):
    missing = object()
    count = 0
    for old, new in itertools.zip_longest(before.execute(query, parameters), after.execute(query, parameters), fillvalue=missing):
        assert old is not missing and new is not missing and old == new, (query, count)
        count += 1
    return count


def storage_counts(db):
    descriptors = {
        c: (n, size) for c, n, size in db.execute(
            "SELECT component,json_array_length(handles),length(CAST(handles AS BLOB)) FROM inherited_prefix_descriptor"
        )
    }
    logical = physical = aliases = descriptor_bytes = 0
    for (component,) in db.execute("SELECT component FROM component_catalog ORDER BY component"):
        assert type(component) is int and component > 0
        full = db.execute(f"SELECT count(*) FROM pc{component}_prefixes").fetchone()[0]
        inherited, size = descriptors.pop(component, (0, 0))
        if inherited:
            real = db.execute(f"SELECT count(*) FROM pc{component}_physical_prefixes").fetchone()[0]
            assert full == real + inherited
        else:
            real = full
        logical += full
        physical += real
        aliases += inherited
        descriptor_bytes += size
    assert not descriptors
    return physical, logical, aliases, descriptor_bytes


def factor_receipt(db, old_count, expected_support):
    digest = hashlib.sha256()
    appended_rows = []
    observations = 0
    for index, raw, raw_sha in db.execute("SELECT i,raw,sha FROM observations ORDER BY i"):
        assert observations == index and sha_bytes(raw) == raw_sha
        rows = list(db.execute("SELECT p,w FROM potentials WHERE i=? ORDER BY p", (index,)))
        assert rows and rows[0][0] == -1 and all(-1 <= parent < index and math.isfinite(weight) for parent, weight in rows)
        if index >= old_count:
            appended_rows.append([[parent, weight] for parent, weight in rows])
        digest.update(canonical([index, raw_sha, rows]) + b"\n")
        observations += 1
    supports = [[parent for parent, _ in row][1:] for row in appended_rows]
    assert supports == [row[:-1] for row in expected_support]
    return digest.hexdigest(), appended_rows, observations


def verify(before_path, after_path, event_id, previous_count, support, *, fixture_action_budget=None):
    before = open_readonly(before_path)
    after = open_readonly(after_path)
    try:
        assert after.execute("PRAGMA quick_check").fetchone() == ("ok",)
        before_meta = {key: json.loads(value) for key, value in before.execute("SELECT k,v FROM meta")}
        meta = {key: json.loads(value) for key, value in after.execute("SELECT k,v FROM meta")}
        assert meta["schema"] == SCHEMA and before_meta["config"] == meta["config"]
        assert before_meta["sequence_id"] == meta["sequence_id"]
        assert before.execute("SELECT count(*) FROM events").fetchone() == (previous_count,)
        assert after.execute("SELECT count(*) FROM events").fetchone() == (previous_count+1,)
        assert exact_prefix(before, after,
                            "SELECT ordinal,event_id,request,prediction,audit FROM events WHERE ordinal<? ORDER BY ordinal",
                            (previous_count,)) == previous_count
        old_count = before.execute("SELECT count(*) FROM observations").fetchone()[0]
        assert exact_prefix(before, after, "SELECT * FROM observations WHERE i<? ORDER BY i", (old_count,)) == old_count
        old_factors = exact_prefix(before, after, "SELECT * FROM potentials WHERE i<? ORDER BY i,p", (old_count,))
        assert old_factors == before.execute("SELECT count(*) FROM potentials").fetchone()[0]
        row = after.execute("SELECT event_id,prediction,audit FROM events WHERE ordinal=?", (previous_count,)).fetchone()
        assert row[0] == event_id
        prediction, audit = json.loads(row[1]), json.loads(row[2])
        assert audit["event_id"] == event_id
        assert prediction["previous_commit_sha256"] == before_meta["state"]["prediction_sha256"]
        assert audit["previous_audit_sha256"] == before_meta["state"]["audit_sha256"]
        assert prediction["commit_sha256"] == sha_bytes(canonical({k: v for k, v in prediction.items() if k != "commit_sha256"}))
        assert audit["prediction_sha256"] == prediction["commit_sha256"] == meta["state"]["prediction_sha256"]
        assert sha_bytes(canonical(audit)) == meta["state"]["audit_sha256"]
        assert meta["state"]["events"] == previous_count+1
        assert not audit["rescored_rows"]
        factors, appended, observations = factor_receipt(after, old_count, support)
        assert factors == audit["factor_rows_sha256"]
        assert observations == audit["observation_count"] and appended == audit["appended_rows"]
        assert audit["new_observations"] == len(support)
        physical, logical, aliases, descriptor_bytes = storage_counts(after)
        limits = meta["config"]
        ledger = dict(policy=POLICY, physical_prefix_records=physical, logical_prefix_records=logical,
                      inherited_prefix_references=aliases, descriptor_payload_bytes=descriptor_bytes,
                      original_numeric_prefix_ceiling=limits["max_total_prefix_nodes"])
        assert audit["prefix_storage_accounting"] == ledger
        assert audit["total_prefix_nodes"] == physical <= limits["max_total_prefix_nodes"]
        frontier = 0
        for (component,) in after.execute("SELECT component FROM component_catalog WHERE live=1"):
            state = json.loads(after.execute(f"SELECT v FROM pc{component}_meta WHERE k='state'").fetchone()[0])
            frontier += len(state["frontier"])
        assert frontier == audit["total_frontier"] <= limits["max_total_frontier"]
        assert 0 <= audit["search_steps"] <= limits["state"]["expansion_budget"]
        action_budget = limits["state"].get("paper_action_budget", fixture_action_budget)
        assert type(action_budget) is int and audit["action_search_budget"] == action_budget
        assert 0 <= audit["action_search_steps"] <= action_budget
        return dict(event_id=event_id, immutable_previous_events=previous_count, unchanged_raw_rows=old_count,
                    unchanged_factor_rows=old_factors, new_factor_support_rows=len(support),
                    prediction_sha256=prediction["commit_sha256"], audit_sha256=meta["state"]["audit_sha256"],
                    storage_ledger=ledger, frontier=frontier, search_steps=audit["search_steps"],
                    action_search_steps=audit["action_search_steps"], immutable_database_readback=True,
                    original_logical_accounting_qualified=False, full_unit14_accepted=False)
    finally:
        after.close()
        before.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "recovered", "terminal", "support", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    terminal = json.loads(args.terminal.read_bytes())
    support = json.loads(args.support.read_bytes())
    assert terminal["status"] == "physical_accounting_event_committed"
    assert terminal["event_calls"] == 1 and terminal["event_ordinal"] == 272
    assert terminal["original_source_and_database_unchanged"] and terminal["historical_events_unchanged"]
    assert sha_file(args.original) == "80a648fc8b1e09d54e2f6eeb9919db827dd0e046b886981139ef0c0b9b6486eb"
    assert sha_file(args.recovered) == terminal["diagnostic_copy"]["sha256"]
    assert args.recovered.stat().st_size == terminal["diagnostic_copy"]["bytes"]
    assert support["event_id"] == terminal["event_id"] and len(support["support_indices"]) == 128
    result = verify(args.original, args.recovered, support["event_id"], 272, support["support_indices"])
    assert result["storage_ledger"] == terminal["storage_ledger"]
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
