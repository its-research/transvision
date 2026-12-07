"""Join independently qualified reports; never qualify their upstream inputs.

Caller must verify report file hashes, frozen oracle sources and applicability.
This function performs coverage/identity checks only and never launches replay.
"""
import hashlib
import json

TASK_ID = "03225babc6c34e45b56f202190ddfcb0"
ORACLES = ("runtime_raw_cache203_context", "structure", "causal",
           "fresh_state", "conditional_action_search")


def join(factors, semantics, *, plan, groups, verifier_sha256):
    expected_plan = hashlib.sha256(json.dumps(
        plan, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    assert factors["task_id"] == TASK_ID
    assert factors["world_size"] == 4
    assert factors["plan_sha256"] == expected_plan
    assert factors["checkpoint"] == plan["checkpoint"]
    assert factors["verifier_sha256"] == verifier_sha256
    assert factors["full_46_sequence_factor_parity"] is True
    assert factors["atol"] == factors["rtol"] == 1e-4
    assert len(groups) == 46 and sum(map(len, groups.values())) == 7445
    rows = factors["sequences"]
    assert len(rows) == len(semantics) == 46
    assert len({row["sequence"] for row in rows}) == 46
    assert {row["sequence"] for row in rows} == set(groups) == set(semantics)
    ordered = sorted(groups)
    bindings = []
    for row in rows:
        sid = row["sequence"]
        assert type(row["rank"]) is int and row["rank"] == ordered.index(sid) % 4
        assert row["events"] == len(groups[sid])
        semantic = semantics[sid]
        assert semantic["sequence_id"] == sid
        assert semantic["database_sha256"] == row["database_sha256"]
        assert semantic["all_five_frozen_oracles_returned"] is True
        structure = semantic["structure"]
        action = semantic["conditional_action_search"]
        assert structure["kind"] == "rbf_independent_recovery_off_history_restricted_structure_mass_v1"
        assert action["kind"] == "rbf_independent_recovery_off_restricted_action_search_v1"
        for restricted in (structure, action):
            assert restricted["database_sha256"] == row["database_sha256"]
            assert restricted["atol"] == restricted["rtol"] == 1e-8
        assert structure["independent_restricted_support_coverage_verified"] is True
        assert structure["original_support_coverage_claimed"] is False
        assert action["restricted_action_search_or_capacity_fallback_verified"] is True
        assert action["unrestricted_model_regret_accepted"] is False
        for name in ORACLES:
            result = semantic[name]
            assert result["events"] == row["events"]
            if "sequence_id" in result:
                assert result["sequence_id"] == sid
        raw = semantic["runtime_raw_cache203_context"]
        assert raw["rows"] == row["factor_rows"]
        for flag in ("complete_original_sequence",
                     "all_203_features_and_world_state_values_bound_to_raw_cache",
                     "all_contexts_bound_to_exact_first_arrival_history"):
            assert raw[flag] is True
        assert semantic["causal"]["observations"] == row["factor_rows"]
        bindings.append({key: row[key] for key in (
            "rank", "sequence", "events", "database_sha256", "archive_sha256",
        )})
    return {
        "task_id": TASK_ID, "plan_sha256": expected_plan,
        "four_rank_semantic_report_coverage": True,
        "sequences": sorted(bindings, key=lambda row: row["sequence"]),
        "scope": "report identity and coverage only; upstream bytes, oracle qualification and applicability remain external",
        "full_forest_accepted": False, "full_scientific_acceptance": False,
    }
