"""Full-grain synthetic report coverage controls; no scientific acceptance."""
import copy
import hashlib
import json

from join_portable_sequence_targets_candidate import join
from verify_portable_sequence_targets_candidate import PINS, ROOT, TASK_ID, SOURCE_EXPECTATION_SHA, FACTOR_ENTRY_SHA, canonical, sha

plan = json.loads((ROOT / "submission.json").read_text())["plan"]
entry_sha = sha(ROOT / "verify_portable_sequence_targets_candidate.py")
events, indexes, reports = [], [], []
snapshot = {"synthetic_only": "no actual terminal collection"}
ids = [f"{i:04}" for i in range(46)]
for i, sequence in enumerate(ids):
    count = 160 if i < 45 else 245
    events.extend([{"sequence_id": sequence}] * count)
    digest = hashlib.sha256(sequence.encode()).hexdigest()
    indexes.append(dict(task_id=TASK_ID, sequence_id=sequence, rank=i % 4,
                        archive_sha256=digest, members=[{"path": "db.sqlite", "sha256": digest}]))
    numeric = dict(
        kind="rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2",
        database_sha256=digest, events=count, labels=count, atol=1e-8, rtol=1e-8,
        actual_selected_operations=count, actual_selected_charged_steps=count,
        all_raw_probe_root_support_and_exclusive_mass_verified=True,
        all_18_features_and_signed_targets_independently_recomputed=True,
        all_probe_operations_and_charged_steps_reconstructed=True,
        full_real_teacher_target_admission=False)
    trajectory = dict(numeric,
        kind="rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2",
        all_initial_live_states_and_archived_prefix_counts_reconstructed=True,
        all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed=True,
        all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed=True)
    reports.append(dict(sequence_id=sequence, task_id=TASK_ID, rank=i % 4,
                        archive_sha256=digest, database_sha256=digest, events=count,
                        submitted_plan_sha256=hashlib.sha256(canonical(plan)).hexdigest(),
                        driver_sha256=entry_sha, oracle_sources=PINS, collection_snapshot=snapshot,
                        scientific_acceptance=False, numeric=numeric, trajectory=trajectory))
    reports[-1]["native_streams"] = dict(all_original_streams_and_commit_chains_verified=True,
        sequence_id=sequence, events=count, labels=count, database_sha256=digest,
        runtime_source_expectation_sha256=SOURCE_EXPECTATION_SHA)

reference_binding = dict(checkpoint_sha256=plan["checkpoint"]["sha256"],
    final_model_sha256=plan["final_refit_model_sha256"],
    numeric_reference_admission_sha256=plan["numeric_reference_admission_sha256"],
    submitted_plan_sha256=hashlib.sha256(canonical(plan)).hexdigest(),
    per_sequence_rows={sid:3 for sid in ids},reference_rows=138)
for report in reports:
    report["factor_entry_sha256"] = FACTOR_ENTRY_SHA
    report["original_factors"] = dict(sequence_id=report["sequence_id"],
        database_sha256=report["database_sha256"],factor_oracle_sha256=PINS["factors.py"],
        atol=1e-4,rtol=1e-4,rows=3,max_abs_error=0.0,reference_binding=reference_binding)


def run(values):
    return join(values, indexes=indexes, plan=plan, events=events,
                collection_snapshot=snapshot, entry_sha256=entry_sha)


result = run(reports)
assert result["events"] == 7445 and result["priority_training_admitted"] is False
checks = {"complete_46_sequence_7445_event_join": True}
mutations = {
    "missing_sequence": lambda r: r.pop(),
    "duplicate_sequence": lambda r: r.__setitem__(1, r[0]),
    "wrong_task": lambda r: r[0].__setitem__("task_id", "other"),
    "wrong_rank": lambda r: r[0].__setitem__("rank", 1),
    "wrong_archive": lambda r: r[0].__setitem__("archive_sha256", "0" * 64),
    "wrong_database": lambda r: r[0].__setitem__("database_sha256", "0" * 64),
    "wrong_plan": lambda r: r[0].__setitem__("submitted_plan_sha256", "0" * 64),
    "wrong_collection": lambda r: r[0].__setitem__("collection_snapshot", {}),
    "wrong_driver": lambda r: r[0].__setitem__("driver_sha256", "0" * 64),
    "wrong_oracle": lambda r: r[0].__setitem__("oracle_sources", {}),
    "missing_events": lambda r: r[0].__setitem__("events", 0),
    "relaxed_tolerance": lambda r: r[0]["numeric"].__setitem__("rtol", 1e-4),
    "missing_trajectory": lambda r: r[0]["trajectory"].__setitem__(
        "all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed", False),
    "label_mismatch": lambda r: r[0]["numeric"].__setitem__("labels", 0),
    "operation_mismatch": lambda r: r[0]["numeric"].__setitem__("actual_selected_operations", 0),
    "charged_steps_mismatch": lambda r: r[0]["numeric"].__setitem__("actual_selected_charged_steps", 0),
    "premature_acceptance": lambda r: r[0].__setitem__("scientific_acceptance", True),
    "unverified_native_streams": lambda r: r[0]["native_streams"].__setitem__(
        "all_original_streams_and_commit_chains_verified", False),
    "wrong_runtime_sources": lambda r: r[0]["native_streams"].__setitem__(
        "runtime_source_expectation_sha256", "0" * 64),
    "wrong_factor_count": lambda r: r[0]["original_factors"].__setitem__("rows", 0),
    "wrong_factor_oracle": lambda r: r[0]["original_factors"].__setitem__("factor_oracle_sha256", "0"*64),
    "relaxed_factor_tolerance": lambda r: r[0]["original_factors"].__setitem__("rtol", 1e-3),
}
for name, mutate in mutations.items():
    altered = copy.deepcopy(reports)
    mutate(altered)
    try:
        run(altered)
    except AssertionError:
        checks[name] = True
    else:
        raise AssertionError(name)
report = dict(passed=True, checks=checks, synthetic_coverage_only=True,
              joiner_sha256=sha(ROOT / "join_portable_sequence_targets_candidate.py"),
              entry_sha256=entry_sha, real_sequence_reports_joined=0, scientific_acceptance=False)
(ROOT / "portable-target-join-check-20261021.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
