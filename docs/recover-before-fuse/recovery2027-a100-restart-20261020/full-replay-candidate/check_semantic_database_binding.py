"""Synthetic metadata mutation controls; no real cohort acceptance."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from bind_semantic_database import TASK_ID, SCHEMA, bind, digest


def main():
    plan = {"checkpoint": {"sha256": "a" * 64},
            "configuration": {"state": {"active_limit": 4}, "limits": {"recovery_off_version": 1}}}
    groups = {f"{i:04d}": [{"event_id": str(j)} for j in range(7400 if i == 45 else 1)]
              for i in range(46)}
    factors = {"task_id": TASK_ID, "world_size": 4, "checkpoint": plan["checkpoint"],
               "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
               "full_46_sequence_factor_parity": True, "atol": 1e-4, "rtol": 1e-4}
    meta = {"schema": SCHEMA, "sequence_id": "0000",
            "config": {"state": {"active_limit": 4}, "recovery_off_version": 1}}
    audit = {"kind": SCHEMA, "sequence_id": "0000", "event_id": "0",
             "recovery_enabled": False, "original_model_risk_certified": False}
    controls = {
        "wrong_schema": lambda m, a: m.update(schema="main_forest"),
        "wrong_sequence": lambda m, a: m.update(sequence_id="0001"),
        "changed_budget": lambda m, a: m["config"]["state"].update(active_limit=16),
        "changed_support_policy": lambda m, a: m["config"].update(recovery_off_version=2),
        "enabled_recovery": lambda m, a: a.update(recovery_enabled=True),
        "promoted_risk": lambda m, a: a.update(original_model_risk_certified=True),
        "wrong_audit_event": lambda m, a: a.update(event_id="other"),
    }
    with tempfile.TemporaryDirectory(prefix="rbf-database-binding-") as temp:
        for label in ["positive", *controls]:
            path = Path(temp) / (label + ".sqlite")
            m, a = deepcopy(meta), deepcopy(audit)
            if label != "positive":
                controls[label](m, a)
            with sqlite3.connect(path) as db:
                db.execute("CREATE TABLE meta(k TEXT PRIMARY KEY,v TEXT)")
                db.executemany("INSERT INTO meta VALUES(?,?)", [(k, json.dumps(v)) for k, v in m.items()])
                db.execute("CREATE TABLE events(ordinal INTEGER,event_id TEXT,audit TEXT)")
                db.execute("INSERT INTO events VALUES(0,'0',?)", (json.dumps(a),))
                db.execute("CREATE TABLE observations(i INTEGER)")
                db.execute("INSERT INTO observations VALUES(0)")
            # Rehash each mutation so semantic binding, rather than a stale
            # byte digest, must reject the altered content.
            row = dict(sequence="0000", rank=0, database_bytes=path.stat().st_size,
                       database_sha256=digest(path), events=1, factor_rows=1)
            f = dict(factors, sequences=[row])
            try:
                result = bind(path, row, plan=plan, factors=f, groups=groups)
            except AssertionError:
                assert label != "positive", label
            else:
                assert label == "positive", "accepted " + label
                assert result["scientific_acceptance"] is False
    print(json.dumps({"synthetic_positive_passed": True,
                      "rehashed_semantic_mutations_rejected": list(controls),
                      "real_database_acceptance": False}))


if __name__ == "__main__":
    main()
