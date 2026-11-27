"""Run the original independent checks for every final-readback-bound sequence."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

from single_sequence_stage_helper_reused_oracle import run_sequence_checks, sha
from verify_native_against_final_readback import TASK, load_coverage, verify_native

RECIPE = "c0fa98c8f4ddeaf9581cbc5404ad6422335136331999ee0e856b3ec8621e77d9"
FROZEN = Path("/Volumes/Data/test/recover-before-fuse")
COLLECTOR_DIR = FROZEN / "source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005"


def checked_input(path, spec):
    assert path.stat().st_size == spec["bytes"] and sha(path) == spec["sha256"]
    return path


def run(args):
    plan = json.loads(args.plan.read_bytes())
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert hashlib.sha256(canonical).hexdigest() == RECIPE
    assert plan["seed"] == 2027 and plan["world_size"] == 4
    events = json.loads(checked_input(args.inputs / "events.json", plan["events"]).read_bytes())
    groups = defaultdict(list)
    for event in events["events"]:
        groups[event["sequence_id"]].append(event)
    assert len(groups) == 46 and len(events["events"]) == 7445
    assert groups.keys() == events["origin_us_by_sequence"].keys()
    owners = {sid: index % 4 for index, sid in enumerate(sorted(groups))}
    coverage = load_coverage(args.readback, owners, args.summary_sha, dict(enumerate(args.rank_shas)))
    receipt_path = args.readback / "receipt.json"
    source_manifest_path = args.readback / "exclusive-source-manifest.json"
    assert sha(receipt_path) == args.receipt_sha
    assert sha(source_manifest_path) == args.manifest_sha
    receipt = json.loads(receipt_path.read_bytes())
    manifest = json.loads(source_manifest_path.read_bytes())
    for manifest_key, plan_key in (
        ("patches", "exclusive_patches"), ("configuration", "configuration"),
        ("original_source", "source"), ("bootstrap_sha256", "bootstrap_sha256"),
        ("source_replacements", "source_replacements"),
        ("CPU_capacity_candidate_admission", "CPU_capacity_candidate_admission"),
    ):
        assert manifest[manifest_key] == plan[plan_key]
    factors = defaultdict(list)
    for spec in plan["forward_outputs"]:
        path = checked_input(args.inputs / (spec["key"] + ".jsonl"), spec)
        with path.open("rb") as source:
            for line in source:
                row = json.loads(line)
                sid = row["sequence_id"]
                assert sid in groups and row["row"] == len(factors[sid])
                factors[sid].append(row)
    assert factors.keys() == groups.keys() and sum(map(len, factors.values())) == 225177
    checkpoint = FROZEN / "artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint"
    checked_input(checkpoint, plan["checkpoint"])
    sys.path.insert(0, str(COLLECTOR_DIR))
    import collect_final_refit_capacity_teacher as collector
    import accept_final_refit_capacity_teacher as acceptor

    collector.validate_rank_report(receipt, TASK, plan, sorted(groups), groups)
    binding = {
        "task_id": TASK, "recipe_sha256": RECIPE, "seed": 2027,
        "original_event_asset": plan["events"], "original_plan": plan,
        "checkpoint_sha256": plan["checkpoint"]["sha256"],
        "final_model_sha256": plan["final_refit_model_sha256"],
        "expected_runtime_sources": collector.runtime_sources(plan),
        "GT_read": False, "test_read": False,
    }
    # Retain every assembled database and both event streams.
    payload = sum(files[name]["bytes"] for files in coverage.values()
                  for name in ("sequence-0.sqlite", "audit.jsonl", "predictions.jsonl"))
    assert shutil.disk_usage(args.output.parent).free >= payload + args.reserve_bytes
    driver, references = acceptor.modules()
    admission = references["cache203"].CacheAdmission(2027, checkpoint)
    oracle_context = (driver, references, admission)
    args.output.mkdir()
    rows = []
    labels = 0
    for sid in sorted(groups):
        native = verify_native(args.production, owners[sid], sid, coverage[sid])

        def progress(event):
            print(json.dumps(dict(event, sequence_id=sid)), flush=True)

        result = run_sequence_checks(
            collector, acceptor, sid, native, groups[sid], binding, factors[sid],
            events["origin_us_by_sequence"][sid], checkpoint, args.output / sid, progress, oracle_context=oracle_context,
        )
        collected = json.loads((args.output / sid / "collection-binding.json").read_bytes())
        assert result["independent_report"]["targets"]["labels"] == collected["labels"]
        labels += collected["labels"]
        path = args.output / (sid + "-independent.json")
        with path.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        rows.append({"sequence_id": sid, "sha256": sha(path), "events": len(groups[sid]),
                     "factors": result["factor_report"]["rows"]})
    assert len(rows) == 46 and sum(r["events"] for r in rows) == 7445
    assert sum(r["factors"] for r in rows) == 225177
    assert sha(receipt_path) == args.receipt_sha and sha(source_manifest_path) == args.manifest_sha
    assert sha(checkpoint) == plan["checkpoint"]["sha256"]
    with (args.output / "summary.json").open("x") as stream:
        json.dump({"production_task": TASK, "production_recipe_sha256": RECIPE,
                   "readback_summary_sha256": args.summary_sha, "readback_rank_sha256": args.rank_shas,
                   "producer_receipt_sha256": args.receipt_sha, "source_manifest_sha256": args.manifest_sha,
                   "events": 7445, "factor_rows": 225177, "labels": labels,
                   "sequence_reports": rows, "all_sequence_oracles_passed": True}, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "inputs", "readback", "production", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--summary-sha", required=True)
    parser.add_argument("--receipt-sha", required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--rank-shas", nargs=4, required=True)
    parser.add_argument("--reserve-bytes", type=int, required=True)
    args = parser.parse_args()
    assert args.reserve_bytes > 0
    run(args)
