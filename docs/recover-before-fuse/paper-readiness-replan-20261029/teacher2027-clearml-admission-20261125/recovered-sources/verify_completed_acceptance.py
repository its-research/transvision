"""Verify a completed teacher2027 acceptance report set against the frozen handoff."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

TASK = "ee2b5167a542488e91292b7c68c47b8c"
RECIPE = "c0fa98c8f4ddeaf9581cbc5404ad6422335136331999ee0e856b3ec8621e77d9"
STAGES = ("structure", "causal", "fresh_state", "action",
          "runtime_raw_cache203_context", "targets")
TARGET_FLAGS = (
    "all_initial_live_states_and_archived_prefix_counts_reconstructed",
    "all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed",
    "all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed",
    "all_raw_probe_root_support_and_exclusive_mass_verified",
    "all_18_features_and_signed_targets_independently_recomputed",
    "all_probe_operations_and_charged_steps_reconstructed",
)


def read(path):
    assert path.is_file() and not path.is_symlink(), path
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def verify(output, handoff, plan, evidence, events, factors, native):
    summary, summary_sha = read(output / "summary.json")
    assert summary["production_task"] == TASK and summary["production_recipe_sha256"] == RECIPE
    assert summary["all_sequence_oracles_passed"] is True
    assert summary["readback_summary_sha256"] == handoff["summary.json"]
    assert summary["producer_receipt_sha256"] == handoff["receipt.json"]
    assert summary["source_manifest_sha256"] == handoff["exclusive-source-manifest.json"]
    assert summary["readback_rank_sha256"] == [handoff[f"replay-rank{i}.json"] for i in range(4)]
    assert len(events) == 46 and events.keys() == native.keys() == factors.keys()
    counts = summary["sequence_reports"]
    assert [row["sequence_id"] for row in counts] == sorted(events)
    expected = {f"{sid}-independent.json" for sid in events}
    assert {p.name for p in output.glob("*-independent.json")} == expected
    labels = 0
    for row in counts:
        sid = row["sequence_id"]
        report, digest = read(output / (sid + "-independent.json"))
        assert digest == row["sha256"] and report["sequence_id"] == sid
        assert report["native_database_sha256"] == native[sid]
        factor = report["factor_report"]
        assert factor["atol"] == factor["rtol"] == 1e-4
        assert factor["rows"] == row["factors"] == factors[sid]
        stages = report["independent_report"]
        assert stages["database_sha256"] == report["collected_database_sha256"]
        assert all(stages[key]["events"] == row["events"] == events[sid] for key in STAGES)
        raw = stages["runtime_raw_cache203_context"]
        assert raw["rows"] == factors[sid] and raw["final_model_sha256"] == plan["final_refit_model_sha256"]
        assert stages["action"]["capacity_undecided_counted_as_optimal"] is False
        assert all(stages["targets"][key] is True for key in TARGET_FLAGS)
        n = stages["targets"]["labels"]
        assert type(n) is int and n >= 0
        labels += n
    assert summary["events"] == sum(events.values()) == 7445
    assert summary["factor_rows"] == sum(factors.values()) == 225177
    assert summary["labels"] == labels > 0
    return dict(summary_sha256=summary_sha, sequence_reports=46, events=7445,
                factor_rows=225177, labels=labels, prerequisite_evidence_sha256=evidence)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "handoff", "plan", "prerequisite", "inputs"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--handoff-sha256", required=True)
    args = ap.parse_args()
    handoff, digest = read(args.handoff.parent / "final-oracle-handoff.json")
    assert digest == args.handoff_sha256 and handoff["task_id"] == TASK
    plan, _ = read(args.plan)
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert hashlib.sha256(canonical).hexdigest() == RECIPE
    prerequisite, evidence = read(args.prerequisite)
    assert prerequisite["main_acceptance_sha256"] == plan["final_main_registered_acceptance_sha256"]
    assert prerequisite["main_byte_evidence_sha256"] == plan["final_main_composed_byte_evidence_sha256"]
    assert prerequisite["main_prerequisite_publication"] == plan["final_main_prerequisite_artifact"]
    native = {}
    _, summary_sha = read(args.handoff / "summary.json")
    checks = {"summary.json": summary_sha}
    for i in range(4):
        name = f"replay-rank{i}.json"
        rank, checks[name] = read(args.handoff / name)
        assert native.keys().isdisjoint(rank)
        native.update({sid: files["sequence-0.sqlite"]["sha256"] for sid, files in rank.items()})
    for name in ("receipt.json", "exclusive-source-manifest.json"):
        _, checks[name] = read(args.handoff / name)
    assert all(handoff["readback_files_sha256"][name] == sha for name, sha in checks.items())
    event_file = args.inputs / "events.json"
    event_json, event_sha = read(event_file)
    assert (event_file.stat().st_size, event_sha) == (plan["events"]["bytes"], plan["events"]["sha256"])
    events = Counter(event["sequence_id"] for event in event_json["events"])
    factors = Counter()
    for spec in plan["forward_outputs"]:
        path = args.inputs / (spec["key"] + ".jsonl")
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]
        assert path.stat().st_size == spec["bytes"]
        with path.open("rb") as stream:
            factors.update(json.loads(line)["sequence_id"] for line in stream)
    print(json.dumps(verify(args.output, checks, plan, evidence, events, factors, native)))


if __name__ == "__main__":
    assert not __import__("sys").flags.optimize
    main()
