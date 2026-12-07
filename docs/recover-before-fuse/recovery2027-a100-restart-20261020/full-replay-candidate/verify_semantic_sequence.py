"""Current four-rank recovery-off semantic entry; no launch or transport.

Use only in a separately admitted CPU environment with fully read-back terminal
archives and a qualified factor report. This entry does not grant that admission.
"""
import hashlib
import importlib.util
from pathlib import Path

from bind_semantic_database import bind
from load_recovery_off_oracles import load

ADAPTER = Path(__file__).resolve().parents[2] / (
    "seed2027-rerun-acceptance-20261008/semantic_sequence_adapter_candidate.py")
ADAPTER_SHA = "1a49975ee0ae4aa864298c9900b20cd7688299a4603ed00dc49d40999dccabee"


def verify(database, row, *, plan, factors, groups, admission, observer):
    identity = bind(database, row, plan=plan, factors=factors, groups=groups)
    assert admission.seed == plan["seed"] == 2027
    assert admission.binding["checkpoint_sha256"] == plan["checkpoint"]["sha256"]
    assert admission.binding["cache_manifest_sha256"] == plan["cache_manifest"]["sha256"]
    assert admission.binding["schedule_sha256"] == plan["events"]["sha256"]
    assert admission.binding["final_model_sha256"] == plan["final_refit_model_sha256"]
    assert row["factor_rows"] == admission.proof["per_sequence_rows"][row["sequence"]]
    assert set(admission.events) == set(groups)
    assert all(admission.events[sid] == groups[sid] for sid in groups)
    assert hashlib.sha256(ADAPTER.read_bytes()).hexdigest() == ADAPTER_SHA
    spec = importlib.util.spec_from_file_location("_rbf_full46_semantic_sequence_adapter", ADAPTER)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    loaded = load()
    result = adapter.verify_sequence(
        database,
        {"sequence_id": row["sequence"], "database_sha256": row["database_sha256"],
         "events": row["events"], "nodes": row["factor_rows"]},
        admission=admission, oracles=loaded["oracles"], observer=observer,
    )
    structure, action = result["structure"], result["conditional_action_search"]
    assert structure["independent_restricted_support_coverage_verified"] is True
    assert structure["original_support_coverage_claimed"] is False
    assert action["restricted_action_search_or_capacity_fallback_verified"] is True
    assert action["unrestricted_model_regret_accepted"] is False
    assert result["fresh_state"]["stored_states_and_chosen_outputs_checked"] is True
    for restricted in (structure, action):
        assert restricted["atol"] == restricted["rtol"] == 1e-8
        assert restricted["database_sha256"] == row["database_sha256"]
    assert bind(database, row, plan=plan, factors=factors, groups=groups) == identity
    assert hashlib.sha256(ADAPTER.read_bytes()).hexdigest() == ADAPTER_SHA
    assert load()["software"] == loaded["software"], "oracle source evidence changed during verification"
    result.update(task_id=factors["task_id"], rank=row["rank"],
                  plan_sha256=factors["plan_sha256"], oracle_software=loaded["software"],
                  scope="one recovery-off sequence only; full cohort and scientific acceptance remain false",
                  full_scientific_acceptance=False)
    return result
