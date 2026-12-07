"""Synthetic checks for quartet scheduling, step logging and bounded row retention."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from bind_selected_context import render
from quartet import GIB, admit, observed_resources, run_group, schedule
from selected_factors import load_selected_factors


def demand_rejection(group, resources, estimates, disk_free, *, memory):
    try:
        admit(group, resources, estimated_bytes=estimates, headroom_bytes=1,
              disk_needed=1, disk_free=disk_free)
    except RuntimeError as exc:
        assert memory in str(exc)
    else:
        raise RuntimeError("bad resource admission passed")


def controls(directory):
    group = ["0001", "0003", "0004", "0005"]
    payload = {sid: i for i, sid in enumerate(["0001", "0002", "0003", "0004", "0005", "0006"])}
    assert schedule(payload, {"0002"}, priority={"0005"}) == [["0005", "0001", "0003", "0004"], ["0006"]]
    resources = {"effective_logical_cpus": 4, "available_memory_bytes": GIB}
    estimates = {sid: GIB // 16 for sid in group}
    demand_rejection(group, dict(resources, available_memory_bytes=1), estimates, 1, memory="memory")
    demand_rejection(group, dict(resources, effective_logical_cpus=3), estimates, 1, memory="CPU")
    demand_rejection(group, resources, estimates, 0, memory="space")

    rows = [{"sequence_id": sid, "row": i, "value": [i, j, i - j]}
            for i in range(32) for j, sid in enumerate(group)]
    raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    path = directory / "factors.jsonl"
    path.write_bytes(raw)
    spec = [{"key": "factors", "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}]
    groups = dict.fromkeys(group)
    for sid in group:
        got = load_selected_factors(directory, spec, groups, sid, len(rows))
        assert got == {sid: [row for row in rows if row["sequence_id"] == sid]}
    path.write_bytes(raw.replace(b'"value": [0, 0, 0]', b'"value": [0, 0, 1]', 1))
    try:
        load_selected_factors(directory, spec, groups, group[-1], len(rows))
    except ValueError as exc:
        assert "SHA" in str(exc)
    else:
        raise RuntimeError("tampering outside selected sequence was accepted")

    def command(sid, root):
        code = "import json,os,time; print(json.dumps({'sequence_id':%r,'completed_events':1}),flush=True); time.sleep(0.4)" % sid
        return [sys.executable, "-Bu", "-c", code], None

    results = run_group(group, directory / "group", command, estimates=estimates, headroom_bytes=1,
                        disk_needed=1, resource_snapshot=lambda:resources, sample_seconds=0.05)
    assert [row["sequence_id"] for row in results] == group
    assert len({row["pid"] for row in results}) == 4
    assert all(row["exit_code"] == 0 and row["step"]["completed_events"] == 1 for row in results)
    steps = [json.loads(line) for line in (directory / "group" / "step-log.jsonl").read_text().splitlines()]
    rank_names = [row["sequence_id"] for row in steps if row["phase"] == "process_started"]
    assert rank_names == group and steps[-1]["all_children_exit_zero"]

    def failure(sid, root):
        return (command(sid, root) if sid != group[1] else
                ([sys.executable, "-B", "-c", "raise SystemExit(9)"], None))
    try:
        run_group(group, directory / "failure", failure, estimates=estimates, headroom_bytes=1,
                  disk_needed=1, resource_snapshot=lambda:resources, sample_seconds=0.05)
    except RuntimeError:
        lines = (directory / "failure" / "step-log.jsonl").read_text().splitlines()
        end = json.loads(lines[-1])
        assert [row["exit_code"] for row in end["sequences"]] == [0, 9, 0, 0]
        assert end["automatic_retry"] is False
    else:
        raise RuntimeError("nonzero exit was accepted")

    return ["exact grouping", "CPU/space/memory refusals", "exact retained rows", "nonselected SHA rejection",
            "four actual PIDs and progress", "failed child evidence and no retry"]


if __name__ == "__main__":
    root = Path.cwd()
    report = {"synthetic_checks_passed": False, "real_inputs_opened": False,
              "production_started": False, "numerical_acceptance_started": False}
    try:
        data = json.loads((root / "first-quartet.json").read_bytes())
        report["first_group"] = data["order"]
        report["required_disk_bytes"] = data["additional_disk_bytes"]
        report["free_bytes"] = shutil.disk_usage(root).free
        report["resources"] = observed_resources()
        report["numeric_entry_sha256"] = hashlib.sha256(render(
            (root / "frozen_numeric.py").read_bytes(),
            (root / "frozen_context.py").read_bytes()).encode()).hexdigest()
        report["checks"] = controls(Path(tempfile.mkdtemp(prefix="controls-", dir=root)))
        report["synthetic_checks_passed"] = True
    finally:
        (root / "preflight-result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
