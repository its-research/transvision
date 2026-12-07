"""Join all target/trajectory reports, retaining separate scientific gates."""
import json
from pathlib import Path

from verify_portable_sequence_targets_candidate import PINS, ROOT, TASK_ID, SOURCE_EXPECTATION_SHA, FACTOR_ENTRY_SHA, canonical, sha
import hashlib
import math


def join(reports, *, indexes, plan, events, collection_snapshot, entry_sha256):
    expected = {}
    for event in events:
        expected.setdefault(event["sequence_id"], []).append(event)
    assert len(expected) == 46 and sum(map(len, expected.values())) == 7445
    assert len(indexes) == len(reports) == 46
    records = {r["sequence_id"]: r for r in indexes}
    assert set(records) == set(expected)
    by_sequence = {}
    plan_sha = hashlib.sha256(canonical(plan)).hexdigest()
    reference_binding = None
    for report in reports:
        sequence = report["sequence_id"]
        assert sequence in records and sequence not in by_sequence
        record = records[sequence]
        assert record["task_id"] == report["task_id"] == TASK_ID
        assert report["rank"] == record["rank"] == sorted(expected).index(sequence) % 4
        assert report["archive_sha256"] == record["archive_sha256"]
        databases = [r for r in record["members"] if r["path"].endswith(".sqlite")]
        assert len(databases) == 1
        assert report["database_sha256"] == databases[0]["sha256"]
        assert report["submitted_plan_sha256"] == plan_sha
        assert report["collection_snapshot"] == collection_snapshot
        assert report["driver_sha256"] == entry_sha256 and report["oracle_sources"] == PINS
        assert report["events"] == len(expected[sequence])
        assert report["scientific_acceptance"] is False
        numeric, trace = report["numeric"], report["trajectory"]
        for result in (numeric, trace):
            assert result["database_sha256"] == report["database_sha256"]
            assert result["events"] == report["events"]
            assert result["atol"] == result["rtol"] == 1e-8
            for key in ("all_raw_probe_root_support_and_exclusive_mass_verified",
                        "all_18_features_and_signed_targets_independently_recomputed",
                        "all_probe_operations_and_charged_steps_reconstructed"):
                assert result[key] is True
            assert result["full_real_teacher_target_admission"] is False
        assert numeric["kind"] == "rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2"
        assert trace["kind"] == "rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2"
        assert numeric["labels"] == trace["labels"] and type(trace["labels"]) is int and trace["labels"] >= 0
        native = report["native_streams"]
        assert native["all_original_streams_and_commit_chains_verified"] is True
        assert native["sequence_id"] == sequence and native["events"] == report["events"]
        assert native["labels"] == numeric["labels"]
        assert native["database_sha256"] == report["database_sha256"]
        assert native["runtime_source_expectation_sha256"] == SOURCE_EXPECTATION_SHA
        factors = report["original_factors"]
        assert report["factor_entry_sha256"] == FACTOR_ENTRY_SHA
        assert factors["factor_oracle_sha256"] == PINS["factors.py"]
        assert factors["database_sha256"] == report["database_sha256"]
        assert factors["sequence_id"] == sequence
        assert factors["atol"] == factors["rtol"] == 1e-4
        assert math.isfinite(factors["max_abs_error"]) and factors["max_abs_error"] >= 0
        binding = factors["reference_binding"]
        assert binding["checkpoint_sha256"] == plan["checkpoint"]["sha256"]
        assert binding["final_model_sha256"] == plan["final_refit_model_sha256"]
        assert binding["numeric_reference_admission_sha256"] == plan["numeric_reference_admission_sha256"]
        assert binding["submitted_plan_sha256"] == plan_sha
        assert set(binding["per_sequence_rows"]) == set(expected)
        assert factors["rows"] == binding["per_sequence_rows"][sequence]
        assert sum(binding["per_sequence_rows"].values()) == binding["reference_rows"]
        if reference_binding is None:
            reference_binding = binding
        assert binding == reference_binding
        assert numeric["actual_selected_operations"] == trace["actual_selected_operations"]
        assert numeric["actual_selected_charged_steps"] == trace["actual_selected_charged_steps"]
        for key in ("all_initial_live_states_and_archived_prefix_counts_reconstructed",
                    "all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed",
                    "all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed"):
            assert trace[key] is True
        by_sequence[sequence] = report
    assert set(by_sequence) == set(expected)
    return dict(task_id=TASK_ID, seed=3407, world_size=4, sequences=sorted(expected), events=7445,
                targets=sum(r["numeric"]["labels"] for r in reports),
                full_46_sequence_target_and_search_trajectory_reports_joined=True,
                all_native_streams_and_commit_chains_joined=True,
                all_final_model_factor_reports_joined=True,
                factor_rows=reference_binding["reference_rows"],
                atol=1e-8, rtol=1e-8, submitted_plan_sha256=plan_sha,
                driver_sha256=entry_sha256, oracle_sources=PINS,
                full_teacher_scientific_acceptance=False, priority_training_admitted=False,
                remaining=["Qualified dataset/cache/model and full causal trajectory admission"])


def join_files(report_paths, *, indexes, plan, events, collection_snapshot):
    paths = [Path(p).absolute() for p in report_paths]
    assert len(set(paths)) == 46
    for path in paths:
        assert not any(p.is_symlink() for p in (path, *path.parents))
    hashes = {str(p): sha(p) for p in paths}
    result = join([json.loads(p.read_text()) for p in paths], indexes=indexes,
                  plan=plan, events=events, collection_snapshot=collection_snapshot,
                  entry_sha256=sha(ROOT / "verify_portable_sequence_targets_candidate.py"))
    assert {str(p): sha(p) for p in paths} == hashes
    return dict(result, reports=hashes, joiner_sha256=sha(Path(__file__)))
