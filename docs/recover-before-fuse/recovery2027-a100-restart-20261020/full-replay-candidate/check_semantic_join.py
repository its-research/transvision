"""Synthetic join controls, not experiment or oracle acceptance."""
from copy import deepcopy
import hashlib
import json

from join_semantic_reports import TASK_ID, ORACLES, join


def main():
    plan = {"checkpoint": {"sha256": "a" * 64}}
    groups = {f"{i:04d}": [None] * (7400 if i == 0 else 1) for i in range(46)}
    factors = {
        "task_id": TASK_ID, "world_size": 4, "checkpoint": plan["checkpoint"],
        "plan_sha256": hashlib.sha256(json.dumps(
            plan, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest(),
        "verifier_sha256": "b" * 64, "full_46_sequence_factor_parity": True,
        "atol": 1e-4, "rtol": 1e-4, "sequences": [],
    }
    semantics = {}
    for i, (sid, events) in enumerate(groups.items()):
        factors["sequences"].append(dict(
            rank=i % 4, sequence=sid, events=len(events), factor_rows=2,
            database_sha256="c" * 64, archive_sha256="d" * 64,
        ))
        report = {name: {"events": len(events)} for name in ORACLES}
        report.update(sequence_id=sid, database_sha256="c" * 64,
                      all_five_frozen_oracles_returned=True)
        report["runtime_raw_cache203_context"].update(
            rows=2, complete_original_sequence=True,
            all_203_features_and_world_state_values_bound_to_raw_cache=True,
            all_contexts_bound_to_exact_first_arrival_history=True,
        )
        report["causal"]["observations"] = 2
        report["structure"].update(
            kind="rbf_independent_recovery_off_history_restricted_structure_mass_v1",
            database_sha256="c" * 64, atol=1e-8, rtol=1e-8,
            independent_restricted_support_coverage_verified=True,
            original_support_coverage_claimed=False,
        )
        report["conditional_action_search"].update(
            kind="rbf_independent_recovery_off_restricted_action_search_v1",
            database_sha256="c" * 64, atol=1e-8, rtol=1e-8,
            restricted_action_search_or_capacity_fallback_verified=True,
            unrestricted_model_regret_accepted=False,
        )
        semantics[sid] = report
    contract = dict(plan=plan, groups=groups, verifier_sha256="b" * 64)
    result = join(factors, semantics, **contract)
    assert result["full_scientific_acceptance"] is False
    mutations = {
        "missing_sequence": lambda f, s: s.pop("0000"),
        "wrong_database": lambda f, s: s["0000"].update(database_sha256="e" * 64),
        "wrong_rank": lambda f, s: f["sequences"][0].update(rank=1),
        "wrong_checkpoint": lambda f, s: f.update(checkpoint={}),
        "wrong_plan": lambda f, s: f.update(plan_sha256="f" * 64),
        "wrong_task": lambda f, s: f.update(task_id="other"),
        "incomplete_oracle": lambda f, s: s["0000"]["fresh_state"].update(events=1),
        "wrong_rows": lambda f, s: s["0000"]["causal"].update(observations=1),
        "unrestricted_structure": lambda f, s: s["0000"]["structure"].update(kind="main_forest_structure"),
        "unrestricted_action": lambda f, s: s["0000"]["conditional_action_search"].update(kind="main_forest_action"),
        "wrong_structure_database": lambda f, s: s["0000"]["structure"].update(database_sha256="e" * 64),
        "wrong_action_database": lambda f, s: s["0000"]["conditional_action_search"].update(database_sha256="e" * 64),
        "relaxed_restricted_tolerance": lambda f, s: s["0000"]["structure"].update(atol=1e-4),
        "missing_restriction_proof": lambda f, s: s["0000"]["structure"].update(independent_restricted_support_coverage_verified=False),
        "promoted_original_support": lambda f, s: s["0000"]["structure"].update(original_support_coverage_claimed=True),
        "promoted_original_regret": lambda f, s: s["0000"]["conditional_action_search"].update(unrestricted_model_regret_accepted=True),
    }
    for label, mutate in mutations.items():
        f, s = deepcopy(factors), deepcopy(semantics)
        mutate(f, s)
        try:
            join(f, s, **contract)
        except AssertionError:
            continue
        raise AssertionError(f"accepted {label}")
    print(json.dumps({"synthetic_positive_passed": True,
                      "negative_controls_passed": list(mutations),
                      "real_semantic_acceptance": False}))


if __name__ == "__main__":
    main()
