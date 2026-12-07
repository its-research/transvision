"""Read-only full-cohort semantic verification in an admitted CPU environment.

No launch, transport, environment admission, or retry authorization is provided.
Requires complete terminal readback and successful full factor verification.
Failed extraction/check scratch is retained; successful scratch is reproducible
from the retained hash-bound archive and removed after its reports are saved.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile

from bind_semantic_database import digest
from join_semantic_reports import TASK_ID, join
from load_recovery_off_oracles import load
from verify_full_outputs import validate_members
from verify_semantic_sequence import verify

HERE = Path(__file__).resolve().parent
EXTERNAL_ROOT = Path("/Volumes/Data/test/recover-before-fuse")


def write_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("readback", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU verification requires CUDA explicitly disabled"
    root, output = args.readback.absolute(), args.output.absolute()
    for path in (root, output):
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert path.is_relative_to(EXTERNAL_ROOT)
    assert not output.exists()
    submission = json.loads((HERE / "full-submission.json").read_text())
    plan = submission["plan"]
    assert submission["task_id"] == TASK_ID
    assert json.loads((HERE / "submitted-verification-plan.json").read_text()) == plan
    factor_path = root / "independent-full-factor-verification.json"
    factors = json.loads(factor_path.read_text())
    verifier_sha = digest(HERE / "verify_full_outputs.py")
    assert factors["verifier_sha256"] == verifier_sha
    assert factors["task_id"] == TASK_ID and factors["world_size"] == 4
    assert factors["full_46_sequence_factor_parity"] is True
    expected_plan = hashlib.sha256(json.dumps(
        plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    assert factors["plan_sha256"] == expected_plan and factors["checkpoint"] == plan["checkpoint"]
    assert factors["atol"] == factors["rtol"] == 1e-4
    events_path = root / "events.json"
    assert digest(events_path) == plan["events"]["sha256"]
    groups = {}
    for event in json.loads(events_path.read_text())["events"]:
        groups.setdefault(event["sequence_id"], []).append(event)
    assert len(groups) == 46 and sum(map(len, groups.values())) == 7445
    assert len(factors["sequences"]) == 46
    assert {r["sequence"] for r in factors["sequences"]} == set(groups)
    assert sum(r["events"] for r in factors["sequences"]) == 7445
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    transport = json.loads((root / "download-receipt.json").read_text())
    assert transport["task_id"] == TASK_ID and transport["full_byte_readback_complete"] is True
    for key in ("receipt", *(f"replay-rank{i}" for i in range(4))):
        path = root / key
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == manifest[key]["content_size"]
        assert digest(path) == manifest[key]["hash"]
    receipt = json.loads((root / "receipt").read_text())
    assert receipt["task_id"] == TASK_ID and receipt["failure"] is None
    assert receipt["plan"] == plan
    assert receipt["all_46_sequences_7445_events_completed"] is True
    assert args.checkpoint.stat().st_size == plan["checkpoint"]["bytes"]
    assert digest(args.checkpoint) == plan["checkpoint"]["sha256"]
    loaded = load()
    admission = loaded["cache_module"].CacheAdmission(2027, args.checkpoint)
    output.mkdir()
    binding = {"task_id": TASK_ID, "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "factor_report_sha256": digest(factor_path), "manifest_sha256": digest(manifest_path),
               "entry_sha256": digest(Path(__file__)), "oracle_software": loaded["software"],
               "input_binding": admission.binding, "scientific_acceptance": False}
    write_new(output / "binding.json", binding)
    reports = {}
    stage = "start"
    try:
        for rank in range(4):
            stage = f"rank{rank}:extract"
            scratch = output / f"rank{rank}-scratch"
            scratch.mkdir()
            with tarfile.open(root / f"replay-rank{rank}") as archive:
                members = archive.getmembers()
                validate_members(members)
                required = sum(m.size for m in members if m.isfile())
                assert shutil.disk_usage(scratch).free > required + 8 * 1024**3
                archive.extractall(scratch, filter="data")
            assert not any(scratch.rglob("*-journal")) and not any(scratch.rglob("*-wal"))
            assert not any(scratch.rglob("*-shm"))
            databases = list(scratch.rglob("*.sqlite"))
            assigned = sorted(groups)[rank::4]
            assert len(databases) == len(assigned)
            assert {p.parent.name for p in databases} == set(assigned)
            for database in sorted(databases):
                sid = database.parent.name
                stage = f"rank{rank}:{sid}:oracles"
                rows = [r for r in factors["sequences"] if r["sequence"] == sid]
                assert len(rows) == 1 and rows[0]["rank"] == rank
                assert rows[0]["archive_sha256"] == manifest[f"replay-rank{rank}"]["hash"]
                report = verify(database, rows[0], plan=plan, factors=factors, groups=groups,
                                admission=admission,
                                observer=lambda p: print(json.dumps(p), flush=True))
                write_new(output / f"sequence-{sid}.json", report)
                reports[sid] = report
            # Only this invocation's successful, newly extracted scratch is removed.
            shutil.rmtree(scratch)
        assert digest(factor_path) == binding["factor_report_sha256"]
        assert digest(manifest_path) == binding["manifest_sha256"]
        assert digest(Path(__file__)) == binding["entry_sha256"]
        assert load()["software"] == loaded["software"]
        result = join(factors, reports, plan=plan, groups=groups, verifier_sha256=verifier_sha)
        write_new(output / "full-semantic-report-coverage.json", result)
        print(json.dumps(result), flush=True)
    except BaseException as error:
        write_new(output / "failure.json", {"stage": stage, "completed_sequences": sorted(reports),
                  "error_type": type(error).__name__, "error": str(error),
                  "failed_scratch_retained": True, "scientific_acceptance": False})
        raise


if __name__ == "__main__":
    main()
