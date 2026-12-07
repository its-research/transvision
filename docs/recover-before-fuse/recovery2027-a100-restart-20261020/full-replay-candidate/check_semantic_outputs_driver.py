"""Synthetic orchestration tests; semantic functions are explicitly stubbed.

Real frozen-oracle integration is tested separately. No scientific acceptance.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import verify_semantic_outputs as driver
from bind_semantic_database import digest


def save(path, value):
    path.write_text(json.dumps(value))


def fixture(base):
    here, root = base / "source", base / "readback"
    here.mkdir(); root.mkdir()
    (here / "verify_full_outputs.py").write_text("# synthetic verifier identity\n")
    checkpoint = base / "checkpoint"; checkpoint.write_bytes(b"fixture")
    events = [{"sequence_id": f"{i:04d}", "event_id": f"{i}-{j}"}
              for i in range(46) for j in range(7400 if i == 45 else 1)]
    save(root / "events.json", {"events": events})
    plan = {"checkpoint": {"sha256": digest(checkpoint), "bytes": checkpoint.stat().st_size},
            "events": {"sha256": digest(root / "events.json")}}
    save(here / "full-submission.json", {"task_id": driver.TASK_ID, "plan": plan})
    save(here / "submitted-verification-plan.json", plan)
    save(root / "receipt", {"task_id": driver.TASK_ID, "failure": None,
                           "plan": plan, "all_46_sequences_7445_events_completed": True})
    manifest = {}
    rows = []
    for rank in range(4):
        archive_path = root / f"replay-rank{rank}"
        with tarfile.open(archive_path, "w") as archive:
            for i in range(rank, 46, 4):
                raw = b"explicit synthetic database; semantic call stubbed"
                member = tarfile.TarInfo(f"rank-{rank}/{i:04d}/forest.sqlite")
                member.size = len(raw); archive.addfile(member, io.BytesIO(raw))
                rows.append(dict(sequence=f"{i:04d}", rank=rank, events=7400 if i == 45 else 1,
                                 factor_rows=1, database_sha256="c" * 64))
    for key in ("receipt", *(f"replay-rank{i}" for i in range(4))):
        manifest[key] = {"hash": digest(root / key), "content_size": (root / key).stat().st_size}
    for row in rows:
        row["archive_sha256"] = manifest[f"replay-rank{row['rank']}"]["hash"]
    factors = {"task_id": driver.TASK_ID, "world_size": 4, "checkpoint": plan["checkpoint"],
               "plan_sha256": driver.hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
               "verifier_sha256": digest(here / "verify_full_outputs.py"),
               "full_46_sequence_factor_parity": True, "atol": 1e-4, "rtol": 1e-4, "sequences": rows}
    save(root / "manifest.json", manifest)
    save(root / "download-receipt.json", {"task_id": driver.TASK_ID, "full_byte_readback_complete": True})
    save(root / "independent-full-factor-verification.json", factors)
    return here, root, checkpoint


def semantic_stub(database, row, **kwargs):
    events = row["events"]
    report = {k: {"events": events} for k in driver.join.__globals__["ORACLES"]}
    report.update(sequence_id=row["sequence"], database_sha256=row["database_sha256"],
                  all_five_frozen_oracles_returned=True)
    report["runtime_raw_cache203_context"].update(rows=1, complete_original_sequence=True,
        all_203_features_and_world_state_values_bound_to_raw_cache=True,
        all_contexts_bound_to_exact_first_arrival_history=True)
    report["causal"]["observations"] = 1
    report["structure"].update(kind="rbf_independent_recovery_off_history_restricted_structure_mass_v1",
        database_sha256=row["database_sha256"], atol=1e-8, rtol=1e-8,
        independent_restricted_support_coverage_verified=True, original_support_coverage_claimed=False)
    report["conditional_action_search"].update(kind="rbf_independent_recovery_off_restricted_action_search_v1",
        database_sha256=row["database_sha256"], atol=1e-8, rtol=1e-8,
        restricted_action_search_or_capacity_fallback_verified=True, unrestricted_model_regret_accepted=False)
    return report


def main():
    outcomes = []
    for label in ("positive", "CUDA_visible", "wrong_plan", "missing_rank", "low_disk", "interrupted_oracle"):
        with tempfile.TemporaryDirectory(prefix="rbf-semantic-driver-") as temp:
            base = Path(temp).resolve()
            here, root, checkpoint = fixture(base)
            output = base / "output"
            if label == "wrong_plan":
                p = root / "independent-full-factor-verification.json"
                value = json.loads(p.read_text()); value["plan_sha256"] = "0" * 64; save(p, value)
            if label == "missing_rank":
                (root / "replay-rank3").unlink()
            calls = []
            def verify(*args, **kwargs):
                if label == "interrupted_oracle" and len(calls) == 10:
                    raise RuntimeError("injected check interruption")
                calls.append(args[1]["sequence"])
                return semantic_stub(*args, **kwargs)
            loaded = {"software": {"synthetic": True}, "cache_module": SimpleNamespace(
                CacheAdmission=lambda *args: SimpleNamespace(binding={"synthetic": True}))}
            with patch.object(driver, "HERE", here), patch.object(driver, "EXTERNAL_ROOT", base), \
                 patch.dict(driver.os.environ, {"CUDA_VISIBLE_DEVICES": "0" if label == "CUDA_visible" else ""}), \
                 patch.object(driver, "load", return_value=loaded), patch.object(driver, "verify", side_effect=verify), \
                 patch.object(driver.shutil, "disk_usage", return_value=SimpleNamespace(free=0 if label == "low_disk" else 16 * 1024**3)), \
                 patch.object(sys, "argv", ["driver", str(root), "--checkpoint", str(checkpoint), "--output", str(output)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                try:
                    driver.main()
                except (AssertionError, FileNotFoundError, RuntimeError):
                    assert label != "positive"
                else:
                    assert label == "positive"
            final = output / "full-semantic-report-coverage.json"
            if label == "positive":
                assert len(calls) == 46 and final.is_file()
                assert not list(output.glob("rank*-scratch"))
                assert json.loads(final.read_text())["full_scientific_acceptance"] is False
            elif label in ("interrupted_oracle", "low_disk"):
                failure = json.loads((output / "failure.json").read_text())
                expected = 10 if label == "interrupted_oracle" else 0
                assert len(failure["completed_sequences"]) == expected
                assert (output / "rank0-scratch").is_dir() and len(list(output.glob("sequence-*.json"))) == expected
                assert not final.exists()
            else:
                assert not output.exists() and not calls
            outcomes.append(label)
    print(json.dumps({"synthetic_driver_controls_passed": outcomes,
                      "semantic_calls_stubbed": True, "real_cohort_acceptance": False}))


if __name__ == "__main__":
    main()
