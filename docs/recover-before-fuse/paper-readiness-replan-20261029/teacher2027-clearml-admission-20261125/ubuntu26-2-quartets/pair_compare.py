"""Run one paired, same-node comparison of the approved four teacher2027 sequences."""

from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

CONFIG = None
ISOLATION = None
NAME = "teacher2027 ubuntu26-2 first quartet four-process comparison once"
CODE = Path("/teacher2027-code")
EVIDENCE = Path("/teacher2027-evidence")
INPUTS = Path("/inputs")
FROZEN = Path("/Volumes/Data/test/recover-before-fuse")
CACHE = Path("/clearml_agent_cache")
PYTHON = "/usr/bin/python3.12"


def data(path):
    return json.loads(path.read_bytes())


def sealed_args(controls, work, target, *args):
    return [PYTHON,"-IB",str(controls/"quartet_restrict.py"),"--writable",str(work),"--",
            PYTHON,"-IBu",str(target),*map(str,args)]


def child_env(work):
    env = {"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":str(work),"TMPDIR":str(work),
           "OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
    for key in ("LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def work_directory(path):
    assert path.parent.resolve(strict=True) == path.parent
    path.mkdir(mode=0o700)
    os.chown(path,65534,65534)
    return path


def gpu_mounts(paths):
    from pair_platform import mount_rows

    current = {p:(flags,kind) for p,flags,kind,root in mount_rows()}
    for alias,original in paths:
        assert alias.resolve(strict=True) == alias and original.resolve(strict=True) == original
        assert os.statvfs(alias).f_flag & os.ST_RDONLY and os.statvfs(original).f_flag & os.ST_RDONLY
        assert alias.samefile(original)
        assert "ro" in current[alias][0] and current[alias][1] in {"ext4","xfs"}


def isolation_check(root, controls, paths, stage):
    from pair_platform import PREREQUISITE_PIN, digest, emit

    gpu_mounts(paths)
    outer = root/"isolation"
    outer.mkdir(mode=0o755)
    work = work_directory(outer/"work")
    gate_source = outer/"isolation_gate.py"
    gate_source.write_bytes((controls/"isolation_gate.py").read_bytes())
    canary = outer/"outside-canary"
    canary.write_bytes(b"untouched")
    canary.chmod(0o666)
    aliases = [str(alias) for alias,_ in paths]
    args = sealed_args(controls,work,gate_source,json.dumps(aliases),work)
    proof = outer/"proof.json"
    with proof.open("xb") as stdout,(outer/"stderr.log").open("xb") as stderr:
        result = subprocess.run(args,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,
                                env=child_env(work),close_fds=True,check=False,timeout=120)
    result.check_returncode()
    observed = data(proof)
    assert observed["readonly_paths"] == aliases and observed["uid"] == 65534
    assert observed["dedicated_output_writable"] is True and len(observed["sockets_denied"]) == 5
    assert observed["outside_write_denied"] is True and canary.read_bytes() == b"untouched"
    assert observed["gpu_device_denied"] is True
    assert digest(EVIDENCE/"prerequisite.json") == stage["prerequisite_sha256"] == PREREQUISITE_PIN
    emit("host_input_isolation_verified", readonly=len(aliases), uid=65534)
    return proof


def locate_children(phase, sequences):
    rss = 0
    live = {}
    for sid in sequences:
        try:
            identity = data(phase/sid/"worker-pid.json")
            status = dict(line.split(":",1) for line in Path(f"/proc/{identity['pid']}/status").read_text().splitlines()
                          if ":" in line)
            if int(status["PPid"]) == identity["wrapper_pid"] and "VmRSS" in status:
                rss += 1024*int(status["VmRSS"].split()[0])
                live[sid] = identity["pid"]
        except (FileNotFoundError,ProcessLookupError,PermissionError,json.JSONDecodeError):
            continue
    return rss,live


@contextmanager
def memory_sampler(phase, sequences, before):
    """Record sampled simultaneous child RSS separately from cgroup/cache residency."""
    from pair_platform import emit

    memory = Path(before["cgroup"])/"memory.current"
    stats = {"cgroup_current_at_start_bytes":before["cgroup_current_bytes"],"interval_seconds":1,
             "cgroup_sampled_peak_bytes":before["cgroup_current_bytes"],"simultaneous_children_sampled_peak_rss_bytes":0,
             "concurrent_children_observed":0,"samples":0}
    done = threading.Event()
    announced = set()

    def sample():
        while not done.is_set():
            if memory.is_file():
                observed = int(memory.read_text())
                stats["cgroup_sampled_peak_bytes"] = max(stats["cgroup_sampled_peak_bytes"] or 0,observed)
            rss,live = locate_children(phase,sequences)
            stats["simultaneous_children_sampled_peak_rss_bytes"] = max(stats["simultaneous_children_sampled_peak_rss_bytes"],rss)
            stats["concurrent_children_observed"] = max(stats["concurrent_children_observed"],len(live))
            for sid,pid in live.items():
                if sid not in announced:
                    emit("numeric_worker_observed",variant=phase.name,sequence_id=sid,pid=pid)
                    announced.add(sid)
            stats["samples"] += 1
            done.wait(1)

    thread = threading.Thread(target=sample,name="quartet-memory-sampling")
    thread.start()
    try:
        yield stats
    finally:
        done.set()
        thread.join()


def semantic(report):
    result = copy.deepcopy(report)
    for name in ("structure","action","targets"):
        stage = result["independent_report"][name]
        elapsed_seconds = stage.pop("elapsed_seconds")
        assert isinstance(elapsed_seconds,(int,float)) and elapsed_seconds >= 0
    return result


def verify_phase(phase, sequences, stage):
    sys.path.insert(0,str(CODE/"prepared"))
    import low_disk_storage as storage
    sys.path.pop(0)

    receipt = data(EVIDENCE/"readback/receipt.json")
    rows = {item["sequence_id"]:item for rank in receipt["ranks"] for item in rank["sequences"]}
    model = receipt["plan"]["final_refit_model_sha256"]
    reports, measurements = {},{}
    for sid in sequences:
        workspace = phase/sid
        attempt = workspace/"attempt"
        report = data(attempt/(sid+"-independent.json"))
        collected = data(attempt/sid/"receipt.json")
        binding = data(attempt/sid/"collection-binding.json")
        specs = rows[sid]
        db = stage["source_readback"]["sources"][sid]["members"]["sequence-0.sqlite"]
        storage._validate_report(report,collected,binding,sid,specs["expected_events"],
                                 specs["factor_parity"]["expected_rows"],model,db["sha256"])
        assert specs["completed"] is True
        assert report["full46_accepted"] is False and report["requires_verified_source_union"] is True
        for section in ("structure","fresh_state","action","runtime_raw_cache203_context","targets"):
            result = report["independent_report"][section]
            assert result["atol"] == result["rtol"] == 1e-8, section
        profile = data(workspace/"usage.json")
        assert profile["exit_code"] == 0 and profile["peak_rss_bytes"] > 0
        reports[sid] = semantic(report)
        measurements[sid] = dict(profile,events=specs["expected_events"],
            factors=specs["factor_parity"]["expected_rows"],labels=report["independent_report"]["targets"]["labels"])
    assert len({p["pid"] for p in measurements.values()}) == 4
    return reports,measurements


def upload_file(task,key,path,evidence):
    from pair_platform import digest,upload

    sha = digest(path)
    size = path.stat().st_size
    upload(task,key,path)
    evidence.append({"key":key,"sha256":sha,"bytes":size})


def compare_phase(task, name, root, stage, controls, production, plan, evidence):
    from pair_platform import GIB,cache_admission,digest,elapsed,emit,physical_admission,startup_clock
    from quartet import run_group

    clock = startup_clock()
    physical_admission(task.id)
    sequences = tuple(plan["order"])
    phase = root/name
    # The original and optimized payload copies are each retained. At each phase
    # require the next complete group to fit with fresh scratch/log capacity.
    disk_need = plan["derived_payload_bytes"]+4*GIB
    before = cache_admission(disk_need,4,36*GIB)
    estimate = dict.fromkeys(sequences,8*GIB)
    emit("four_process_phase_starting", variant=name, sequences=sequences, resources=before)

    def cmd(sid, work_root):
        assert sid in sequences
        work_root.parent.chmod(0o755)
        work_root.chmod(0o755)
        work = work_directory(work_root/"attempt")
        args = sealed_args(controls,work,CODE/(name+".py"),
            "--code",CODE,"--evidence",EVIDENCE,"--inputs",INPUTS,"--production",production,
            "--output",work,"--sequence",sid,"--prerequisite-sha",stage["prerequisite_sha256"],
            "--reserve-bytes",GIB)
        return [PYTHON,"-IBu",str(controls/"measure_child.py"),*args],child_env(work)

    numerical_clock = startup_clock()
    with memory_sampler(phase,sequences,before) as memory:
        ended = run_group(sequences,phase,cmd,estimates=estimate,headroom_bytes=4*GIB,
                          disk_needed=disk_need,sample_seconds=20)
    group_time = elapsed(numerical_clock)
    assert len(ended) == 4 and all(row["exit_code"] == 0 for row in ended)
    reports,metrics = verify_phase(phase,sequences,stage)
    for sid in sequences:
        for key,path in (("report",phase/sid/"attempt"/(sid+"-independent.json")),
                         ("stdout",phase/sid/"numeric.stdout"),("stderr",phase/sid/"numeric.stderr"),
                         ("usage",phase/sid/"usage.json")):
            upload_file(task,f"{name}-{sid}-{key}",path,evidence)
    upload_file(task,f"{name}-steps",phase/"step-log.jsonl",evidence)
    phase_result = {"variant":name,"program_sha256":digest(CODE/(name+".py")),"sequences":metrics,
                    "group_memory":memory,"numeric_group_wall":group_time,"end_to_end_wall":elapsed(clock),
                    "exact_four_worker_processes":True}
    emit("four_process_phase_verified", variant=name, metrics=phase_result)
    return reports,phase_result


def run(task, root, controls):
    from clearml import Task
    from pair_platform import (BASELINE_PIN, GIB, OPTIMIZED_PIN, WORKER, cache_admission,
                               digest, elapsed, emit, physical_admission, small_readback, startup_clock, upload)
    from stream_registered_archive import write_new

    clock = startup_clock()
    parent = Task.get_task(task_id=CONFIG["stage_task"])
    assert parent.data.last_worker == WORKER
    assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest() == CONFIG["stage_entry_sha256"]
    upstream = small_readback(parent,"quartet-stage",CONFIG["stage_sha256"],root/"stage-readback.json")
    stage = data(root/"stage-readback.json")
    assert stage["task_id"] == parent.id and stage["worker"] == WORKER and stage["comparison_started"] is False
    assert stage["paths"] == CONFIG["paths"] and stage["code_files_sha256"] == CONFIG["code_sha256"]
    hashes = {str(p.relative_to(CODE)):digest(p) for p in sorted(CODE.rglob("*")) if p.is_file()}
    assert hashes == CONFIG["code_sha256"]
    assert hashes["baseline.py"] == BASELINE_PIN and hashes["optimized.py"] == OPTIMIZED_PIN
    plan = data(CODE/"first-quartet.json")
    stage_props = stage["source_readback"]
    assert set(stage_props["sources"]) == set(plan["order"])
    assert all(row["raw_eof_verified"] is row["gzip_eof_verified"] is True and len(row["members"]) == 7
               for row in stage_props["sources"].values())
    production = CACHE/Path(CONFIG["paths"]["production"]).name
    paths = [(production,Path(CONFIG["paths"]["production"])),(CODE,Path(CONFIG["paths"]["code"])),
             (EVIDENCE,Path(CONFIG["paths"]["evidence"])),(INPUTS,Path(CONFIG["paths"]["inputs"])),
             (FROZEN,Path(CONFIG["paths"]["oracle_namespace"]))]
    assert os.statvfs(Path(CONFIG["paths"]["code"]).parent).f_flag & os.ST_RDONLY
    physical_admission(task.id)
    cache_admission(2*plan["derived_payload_bytes"]+8*GIB,4,36*GIB)
    isolation = isolation_check(root,controls,paths,stage)
    evidence = []
    upload_file(task,"isolation-proof",isolation,evidence)
    baseline,first = compare_phase(task,"baseline",root,stage,controls,production,plan,evidence)
    optimized,second = compare_phase(task,"optimized",root,stage,controls,production,plan,evidence)
    differences = [sid for sid in plan["order"] if baseline[sid] != optimized[sid]]
    assert not differences, ("independent results differ beyond timing fields",differences)
    result = root/"comparison.json"
    write_new(result,{"task_id":task.id,"source_stage":upstream,"sequences":plan["order"],"processes_per_variant":4,
        "variant_order":["baseline","optimized"],"science_report_equal_excluding_stage_timing":True,
        "excluded_timing_fields":[f"independent_report.{name}.elapsed_seconds" for name in ("structure","action","targets")],
        "semantic_atol":1e-8,"semantic_rtol":1e-8,"factor_atol":1e-4,"factor_rtol":1e-4,
        "baseline":first,"optimized":second,"whole_comparison_wall":elapsed(clock),"evidence":evidence,
        "full46_accepted":False,"automatic_retry":False})
    upload(task,"quartet-comparison",result)
    emit("quartet_comparison_completed",report_sha256=digest(result))


def main():
    from clearml import Task

    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name=NAME,
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,
        output_uri="http://10.100.34.118:8081")
    task.reload()
    assert Path(__file__).read_bytes() == task.data.script.diff.encode()
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(CODE))
    from pair_platform import task_identity,upload
    from stream_registered_archive import write_new
    task_identity(task,NAME)
    root = CACHE/("teacher2027-quartet-pair-"+task.id)
    root.mkdir(mode=0o755)
    controls = root/"controls"
    controls.mkdir(mode=0o755)
    for name,source in ISOLATION.items():
        assert Path(name).name == name
        with (controls/name).open("x") as stream:
            stream.write(source)
    try:
        run(task,root,controls)
    except Exception as exc:
        evidence = []
        from pair_platform import SEQUENCES
        for variant in ("baseline","optimized"):
            phase = root/variant
            candidates = [(variant+"-steps",phase/"step-log.jsonl")]
            for sid in SEQUENCES:
                workspace = phase/sid
                candidates.extend((f"{variant}-{sid}-{label}",workspace/name) for label,name in
                    (("stdout","numeric.stdout"),("stderr","numeric.stderr"),("usage","usage.json")))
            for key,path in candidates:
                if path.is_file() and key not in task.artifacts:
                    upload_file(task,key,path,evidence)
        for name in ("proof.json","stderr.log"):
            path = root/"isolation"/name
            if path.is_file() and path.stat().st_size:
                upload_file(task,"isolation-"+name.split(".")[0]+"-failure",path,evidence)
        proof = root/"failure.json"
        write_new(proof,{"task_id":task.id,"error_type":type(exc).__name__,"error":str(exc),
            "root":str(root),"automatic_retry":False,"comparative_acceptance":False,"evidence":evidence})
        upload(task,"quartet-comparison-failure",proof)
        raise
    task.close()


if __name__ == "__main__":
    main()
