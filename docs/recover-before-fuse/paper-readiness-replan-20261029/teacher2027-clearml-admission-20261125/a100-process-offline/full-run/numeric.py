"""Offline per-sequence core. The admitted ClearML supervisor owns isolation and exits."""
if not __debug__:
    raise RuntimeError("Python assertions are required for this verifier")

import argparse
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

HANDOFF_SHA = "1b6ac357ab07098b16441b0e7440e5d1abc0d6426717a2f340a05a518a68b636"
CONTEXT_SHA = "b145d2096ac237fe313f4de2e47b9d09fa5b27af35d328d859e6ab80f7431ae9"
STORAGE_SHA = "80a0db4605a19d5a2684b5c6569972097834e4f7073dc8debd06568f0e7a272d"
FROZEN = Path("/Volumes/Data/test/recover-before-fuse")
TASK = "ee2b5167a542488e91292b7c68c47b8c"


def load(path, name, sha):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def readonly(path):
    assert path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY, path


def check_child():
    assert sys.platform == "linux" and __debug__ and os.geteuid() == os.getegid() == 65534
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    assert all(int(status[name], 16) == 0 for name in ("CapEff", "CapPrm", "CapInh", "CapAmb"))
    assert int(status["NoNewPrivs"]) == 1 and int(status["Seccomp"]) == 2
    for family, kind in [(socket.AF_INET, socket.SOCK_STREAM), (socket.AF_INET6, socket.SOCK_STREAM),
                         (socket.AF_INET, socket.SOCK_DGRAM), (socket.AF_UNIX, socket.SOCK_STREAM),
                         (socket.AF_NETLINK, socket.SOCK_RAW)]:
        try:
            with socket.socket(family, kind):
                raise RuntimeError("Socket creation succeeded in numerical child")
        except OSError as exc:
            assert exc.errno == errno.EPERM


def context_args(root, inputs, handoff):
    pins = handoff["readback_files_sha256"]
    return SimpleNamespace(
        plan=inputs / "production-plan.json", inputs=inputs, readback=root / "readback",
        prerequisite=root / "prerequisite.json", handoff_sha256=HANDOFF_SHA,
        summary_sha=pins["summary.json"], receipt_sha=pins["receipt.json"],
        manifest_sha=pins["exclusive-source-manifest.json"],
        rank_shas=[pins[f"replay-rank{i}.json"] for i in range(4)])


def run(args):
    check_child()
    source = args.production
    canonical_source = Path("/clearml_agent_cache") / ("rbf-teacher2027-production-" + TASK)
    assert source.name == canonical_source.name
    for path in (source, canonical_source, FROZEN, args.code, args.evidence, args.inputs):
        readonly(path)
    assert (source.stat().st_dev, source.stat().st_ino) == (canonical_source.stat().st_dev, canonical_source.stat().st_ino)
    assert args.output.resolve(strict=True) == args.output and not os.statvfs(args.output).f_flag & os.ST_RDONLY
    context = load(args.code / "prepared/run_teacher2027_low_disk.py", "frozen_context", CONTEXT_SHA)
    storage = load(args.code / "prepared/low_disk_storage.py", "budget", STORAGE_SHA)
    handoff = context.read_json(args.evidence / "final-oracle-handoff.json", HANDOFF_SHA)
    inputs = context_args(args.evidence, args.inputs, handoff)
    prereq = context.read_json(inputs.prerequisite, args.prerequisite_sha)
    assert prereq.get("original_teacher_admission_passed") is True
    ctx = context.load_context(inputs)
    sid = args.sequence
    assert sid in ctx["groups"] and len(ctx["groups"]) == 46
    proof_spec = ctx["plan"]["final_main_prerequisite_artifact"]
    assert context.sha(args.evidence / "final-main-prerequisite.json") == proof_spec["sha256"] == prereq["registered_proof_sha256"]
    capacity = storage.make_capacity_plan(ctx["coverage"], concurrency=1, reserve_bytes=args.reserve_bytes,
                                          source_pending_bytes=0)
    fs = os.statvfs(args.output)
    budget = storage.check_launch_capacity(capacity, sequences=[sid], free_bytes=fs.f_frsize * fs.f_bavail)
    print(json.dumps(dict(stage="sequence_storage_admission", sequence_id=sid, budget=budget)), flush=True)
    native = ctx["native_check"].verify_native(source, ctx["owners"][sid], sid, ctx["coverage"][sid])
    output = args.output / sid
    report_path = args.output / (sid + "-independent.json")
    assert not output.exists() and not report_path.exists()

    def progress(event):
        print(json.dumps(dict(event, sequence_id=sid), allow_nan=False), flush=True)

    result = ctx["helper"].run_sequence_checks(
        ctx["collector"], ctx["acceptor"], sid, native, ctx["groups"][sid], ctx["binding"],
        ctx["factors"][sid], ctx["envelope"]["origin_us_by_sequence"][sid], ctx["checkpoint"], output, progress)
    collection = context.read_json(output / "collection-binding.json")
    assert result["independent_report"]["targets"]["labels"] == collection["labels"]
    assert result["native_database_sha256"] == ctx["coverage"][sid]["sequence-0.sqlite"]["sha256"]
    context.write_once(report_path, result)
    print(json.dumps(dict(sequence_id=sid, numeric_report_sha256=context.sha(report_path),
                          full46_accepted=False, external_readback_pending=True)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "evidence", "inputs", "production", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--prerequisite-sha", required=True)
    parser.add_argument("--reserve-bytes", required=True, type=int)
    run(parser.parse_args())
