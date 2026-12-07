"""Bind a collected recovery-off database before invoking independent oracles.

No task dispatch, extraction, database writes, or scientific acceptance occurs.
Caller must first qualify the complete terminal artifact and factor reports.
"""
import hashlib
import json
from pathlib import Path
import sqlite3

TASK_ID = "03225babc6c34e45b56f202190ddfcb0"
SCHEMA = "persistent_exclusive_event_boundary_recovery_off_v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bind(database, row, *, plan, factors, groups):
    path = Path(database)
    assert path.is_file() and not path.is_symlink()
    assert not any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal", "-shm"))
    assert factors["task_id"] == TASK_ID and factors["world_size"] == 4
    expected_plan = hashlib.sha256(json.dumps(
        plan, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    assert factors["plan_sha256"] == expected_plan
    assert factors["checkpoint"] == plan["checkpoint"]
    assert factors["full_46_sequence_factor_parity"] is True
    assert factors["atol"] == factors["rtol"] == 1e-4
    assert len(groups) == 46 and sum(map(len, groups.values())) == 7445
    sid = row["sequence"]
    assert type(row["rank"]) is int and row["rank"] == sorted(groups).index(sid) % 4
    assert row in factors["sequences"]
    assert len([r for r in factors["sequences"] if r["sequence"] == sid]) == 1
    assert path.stat().st_size == row["database_bytes"]
    assert digest(path) == row["database_sha256"]
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        metadata = {k: json.loads(v) for k, v in db.execute("SELECT k,v FROM meta")}
        assert metadata["schema"] == SCHEMA and metadata["sequence_id"] == sid
        config = metadata["config"]
        assert config["state"] == plan["configuration"]["state"]
        assert {k: v for k, v in config.items() if k != "state"} == plan["configuration"]["limits"]
        expected_ids = [event["event_id"] for event in groups[sid]]
        records = db.execute("SELECT ordinal,event_id,audit FROM events ORDER BY ordinal")
        observed = 0
        for ordinal, event_id, payload in records:
            assert ordinal == observed and ordinal < len(expected_ids)
            assert event_id == expected_ids[ordinal]
            audit = json.loads(payload)
            assert audit["kind"] == SCHEMA and audit["sequence_id"] == sid
            assert audit["event_id"] == event_id
            assert audit["recovery_enabled"] is False
            assert audit["original_model_risk_certified"] is False
            observed += 1
        assert observed == row["events"] == len(expected_ids)
        assert db.execute("SELECT count(*) FROM observations").fetchone()[0] == row["factor_rows"]
    assert digest(path) == row["database_sha256"]
    return {"sequence_id": sid, "rank": row["rank"],
            "database_sha256": row["database_sha256"],
            "configuration_and_event_identity_bound": True,
            "semantic_oracles_executed": False, "scientific_acceptance": False}
