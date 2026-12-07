"""Exercise five actual frozen oracles on the declared historical tiny fixture.

The admission envelope is synthetic. This never admits current cohort inputs,
runtime equivalence, experiment outputs, or performance.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile


def main():
    base = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(base / "tests/event_track_v2x"))
    fixture_path = base / "tests/event_track_v2x/test_recovery_off_full_oracle_integration.py"
    spec = importlib.util.spec_from_file_location("_rbf_full46_tiny_fixture", fixture_path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    from verify_semantic_sequence import verify
    from bind_semantic_database import TASK_ID
    with tempfile.TemporaryDirectory(prefix="rbf-semantic-entry-fixture-") as temp:
        database, digest, admission, *_ = fixture.frozen_fixture(Path(temp))
        with sqlite3.connect(database) as db:
            meta = {k: json.loads(v) for k, v in db.execute("SELECT k,v FROM meta")}
            count = db.execute("SELECT count(*) FROM observations").fetchone()[0]
        sid = meta["sequence_id"]
        events = admission.events[sid]
        groups = {f"{i:04d}": [{"event_id": str(j)} for j in range(7398 if i == 45 else 1)]
                  for i in range(46)}
        groups[sid] = events
        admission.events, admission.seed = groups, 2027
        admission.binding = {"checkpoint_sha256": "a" * 64, "cache_manifest_sha256": "b" * 64,
                             "schedule_sha256": "c" * 64, "final_model_sha256": "d" * 64}
        plan = {"seed": 2027, "checkpoint": {"sha256": "a" * 64},
                "cache_manifest": {"sha256": "b" * 64}, "events": {"sha256": "c" * 64},
                "final_refit_model_sha256": "d" * 64,
                "configuration": {"state": meta["config"]["state"],
                                  "limits": {k: v for k, v in meta["config"].items() if k != "state"}}}
        row = {"sequence": sid, "rank": sorted(groups).index(sid) % 4,
               "database_bytes": database.stat().st_size, "database_sha256": digest,
               "events": len(events), "factor_rows": count}
        factors = {"task_id": TASK_ID, "world_size": 4, "checkpoint": plan["checkpoint"],
                   "plan_sha256": hashlib.sha256(json.dumps(
                       plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                   "full_46_sequence_factor_parity": True, "atol": 1e-4, "rtol": 1e-4, "sequences": [row]}
        result = verify(database, row, plan=plan, factors=factors, groups=groups,
                        admission=admission, observer=lambda _: None)
        assert result["all_five_frozen_oracles_returned"] is True
        assert result["full_scientific_acceptance"] is False
        print(json.dumps({"small_fixture_all_five_real_oracle_calls_passed": True,
                          "events": len(events), "nodes": count,
                          "real_cohort_input_envelope_used": False,
                          "current_runtime_qualified": False, "scientific_acceptance": False}))


if __name__ == "__main__":
    main()
