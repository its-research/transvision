"""One-shot metadata observation; never authorizes numerical acceptance."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

from clearml import Task

PRODUCER = "ee2b5167a542488e91292b7c68c47b8c"
ORACLE = "98b1b028defb433a947781c9b0b0c59f"
CACHE = Path("/clearml_agent_cache")
# Capacity admission belongs to the manifest-bound low-retention runner. A
# metadata observation cannot infer the largest sequence from aggregate sizes.
STORAGE_POLICY = "teacher2027-sequence-release-v1"


def mount_rows():
    result = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields, tail = left.split(), right.split()
        point = fields[4].replace("\\040", " ")
        result.append(dict(device=fields[2], root=fields[3], point=point,
                           flags=fields[5].split(","), filesystem=tail[0]))
    return result


def space(path):
    s = os.statvfs(path)
    return dict(available_bytes=s.f_bavail * s.f_frsize,
                total_bytes=s.f_blocks * s.f_frsize,
                available_inodes=s.f_favail)


RANKS = {'rank-0': ['0000', '0005', '0018', '0029', '0034', '0040', '0049', '0056', '0066', '0077', '0081', '0093'], 'rank-1': ['0001', '0008', '0022', '0030', '0035', '0041', '0050', '0057', '0068', '0078', '0082', '0094'], 'rank-2': ['0002', '0010', '0023', '0032', '0036', '0047', '0054', '0060', '0070', '0079', '0084'], 'rank-3': ['0004', '0016', '0025', '0033', '0037', '0048', '0055', '0062', '0072', '0080', '0087']}
NAMES = ['audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json', 'resources.json', 'sequence-0.sqlite', 'timings.json']

def main():
    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",
                     task_name="teacher2027 A100 next quartet deduplicated resource observation once 20261128",
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False,
                     output_uri="http://10.100.34.118:8081")
    task.reload()
    report = dict(task_id=task.id, observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  hostname=platform.node(), platform=platform.platform(),
                  worker=task.data.to_dict().get("last_worker"),
                  entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  observation_only=True, numerical_acceptance_started=False,
                  full_readback_started=False, original_payload_opened=False,
                  source_modified=False, automatic_retry=False,
                  launch_admitted=False, producer=PRODUCER, oracle=ORACLE,
                  storage_policy=STORAGE_POLICY,
                  capacity_admission_passed=False,
                  required_additional_bytes=None,
                  capacity_plan_pending="Complete pinned 322-member coverage, actual concurrency and low-retention lifecycle admission")
    errors = []
    try:
        report["container"] = task.data.to_dict().get("container", {})
        proc = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=20, check=False)
        report["gpu_query"] = dict(exit=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        # Enumerate only mounts; no directory or payload scan.
        mounts = mount_rows()
        covering = [m for m in mounts if CACHE.is_relative_to(Path(m["point"]))]
        report["cache_mount"] = max(covering, key=lambda m: len(Path(m["point"]).parts))
        report["cache_space"] = space(CACHE)
        report["visible_xfs_mounts"] = []
        for mount in mounts:
            if mount["filesystem"] == "xfs":
                row = dict(mount)
                try:
                    row["space"] = space(mount["point"])
                except OSError as exc:
                    row["statvfs_error"] = type(exc).__name__ + ": " + str(exc)
                report["visible_xfs_mounts"].append(row)
        root = CACHE / ("rbf-teacher2027-production-" + PRODUCER)
        report["canonical_source_directory_present"] = root.is_dir()
        sizes = {}
        problems = []
        for rank, seqs in RANKS.items():
            for sid in seqs:
                folder = root / rank / sid
                if folder.resolve() != folder or not folder.is_dir():
                    problems.append(str(folder))
                    continue
                if set(os.listdir(folder)) != set(NAMES):
                    problems.append(str(folder))
                    continue
                if any((folder / name).is_symlink() or not (folder / name).is_file() for name in NAMES):
                    problems.append(str(folder))
                    continue
                sizes[sid] = {name: (folder / name).stat().st_size for name in NAMES}
        report["native_sizes"] = sizes
        selected = ["0008", "0005", "0004", "0001"]
        report["candidate_sequences"] = selected
        report["excluded_existing"] = ["0010", "0025", "0033", "0016", "0018"]
        report["cpu_max"] = Path("/sys/fs/cgroup/cpu.max").read_text()
        report["memory_max"] = Path("/sys/fs/cgroup/memory.max").read_text()
        report["candidate_additional_bytes"] = sum(
            sum(sizes[sid].values()) for sid in selected) * 2 + 16 * 1024**3
        report["candidate_capacity_available"] = report["cache_space"]["available_bytes"] >= report["candidate_additional_bytes"]
        report["missing_or_unexpected"] = problems
        report["output_is_xfs"] = report["cache_mount"]["filesystem"] == "xfs"
        report["observed_capacity_sufficient_for_candidate_route"] = None
        report["capacity_formula"] = (
            "additional free = unstaged required inputs + peak of unpruned sequences "
            "+ explicit bounded evidence/log/scratch allowance; count each filesystem separately")
        report["cpu_affinity_count"] = len(os.sched_getaffinity(0))
        report["memory_available"] = next((line for line in Path("/proc/meminfo").read_text().splitlines()
                                            if line.startswith("MemAvailable:")), None)
        report["still_unproven"] = ["322 original file identities and full readback",
                                     "manifest-bound peak capacity and sequence-release lifecycle",
                                     "actual immutable input isolation",
                                     "frozen numerical runtime including known 0010 failure",
                                     "all 46 independent six-stage reports"]
    except Exception as exc:
        errors.append(type(exc).__name__ + ": " + str(exc))
    report["observation_errors"] = errors
    out = CACHE / ("teacher2027-capacity-observation-" + task.id)
    out.mkdir(exist_ok=False)
    target = out / "resource-observation.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    task.upload_artifact("resource-observation", artifact_object=target, wait_on_upload=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    task.flush(wait_for_uploads=True)
    task.close()
    if errors:
        raise RuntimeError("Metadata observation failed; no acceptance or automatic retry")


if __name__ == "__main__":
    main()
