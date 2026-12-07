"""Stage only the approved four native archives and their pinned shared oracle."""

import base64
import hashlib
import json
from pathlib import Path
import sys

FILES = None
NAME = "teacher2027 ubuntu26-2 first quartet source readback once"


def run(task, root, files):
    import oracle_stage
    from clearml import Task
    from pair_platform import (BASELINE_PIN, CACHE, GIB, OPTIMIZED_PIN, PREREQUISITE_PIN, PREFLIGHT_ENTRY,
        PREFLIGHT_ID, PREFLIGHT_REPORT, SEQUENCES, WORKER, cache_admission, digest, elapsed, emit,
        physical_admission, small_readback, startup_clock, upload)
    from prepare_binding import prepare
    from stage_first_sources import load_members, stream_sources
    from stream_registered_archive import stage_archive, write_new

    plan = json.loads((files/"first-quartet.json").read_bytes())
    assert tuple(plan["order"]) == SEQUENCES
    source_clock = startup_clock()
    needed = plan["additional_disk_bytes"] + plan["derived_payload_bytes"] + 4*GIB
    physical = physical_admission(task.id)
    resources = cache_admission(needed, 4, 8*GIB)
    preflight = Task.get_task(task_id=PREFLIGHT_ID)
    assert preflight.data.last_worker == WORKER
    assert hashlib.sha256(preflight.data.script.diff.encode()).hexdigest() == PREFLIGHT_ENTRY
    small_readback(preflight, "quartet-preflight", PREFLIGHT_REPORT, root/"prior-preflight.json")
    prior = json.loads((root/"prior-preflight.json").read_bytes())
    assert prior["synthetic_checks_passed"] is True and tuple(prior["first_group"]) == SEQUENCES
    assert prior["numeric_entry_sha256"] == OPTIMIZED_PIN
    assert digest(files/"baseline.py") == BASELINE_PIN and digest(files/"optimized.py") == OPTIMIZED_PIN
    emit("source_stage_admitted", **resources, physical=physical)

    evidence = root/"evidence"
    hist = files/"historical"
    prerequisite = prepare(evidence, (hist/"final-oracle-handoff.json").read_bytes(),
                           (hist/"summary.json").read_bytes(), (hist/"registered.json").read_bytes())
    assert prerequisite == PREREQUISITE_PIN
    expected = load_members(evidence, plan)
    production = stream_sources(plan, evidence, root/"sources", stage_archive=stage_archive, write_new=write_new)
    source_ready = json.loads((root/"sources/source-ready.json").read_bytes())
    assert set(source_ready["sources"]) == set(SEQUENCES)
    assert sum(len(row["members"]) for row in source_ready["sources"].values()) == 28
    for sid,(rank, members) in expected.items():
        result = source_ready["sources"][sid]
        assert result["members"] == members and (result["archive_bytes"],result["archive_sha256"]) == (
            plan["archives"][sid]["bytes"],plan["archives"][sid]["sha256"])
        assert result["gzip_eof_verified"] is result["raw_eof_verified"] is True
        assert production.joinpath(f"rank-{rank}",sid).is_dir()
    emit("four_native_archives_verified", files=28, compressed_bytes=plan["archive_total_bytes"])
    upload(task,"quartet-native-source-readback",root/"sources/source-ready.json")

    registration = oracle_stage.artifact_registration()
    assert (registration["task"],registration["bytes"],registration["sha256"]) == (
        plan["oracle_task"],plan["oracle_archive_bytes"],plan["oracle_archive_sha256"])
    archive = root/"frozen-oracle.tar.gz"
    emit("frozen_oracle_restore_started", bytes=registration["bytes"])
    oracle_stage.fetch(archive,registration)
    from recovered_sources_receiver import unpack
    expanded = root/"expanded"
    unpack(archive,expanded,64*1024**2)
    assert oracle_stage.artifact_registration() == registration
    proof = json.loads((expanded/"receive-proof.json").read_bytes())
    assert proof == {"package_sha256":oracle_stage.PACKAGE_SHA, "manifest_sha256":oracle_stage.MEMBER_MANIFEST_SHA,
                     "payload_members_verified":32748}
    assert digest(expanded/"member-sha256.json") == oracle_stage.MEMBER_MANIFEST_SHA

    receipt = root/"stage.json"
    write_new(receipt, {"task_id":task.id, "worker":WORKER,"source_readback":source_ready,
        "source_readback_sha256":digest(root/"sources/source-ready.json"),
        "paths":{"code":str(files),"production":str(production),"evidence":str(evidence),
                 "oracle_namespace":str(expanded/"oracle-namespace"),"inputs":str(expanded/"inputs")},
        "code_files_sha256":{str(p.relative_to(files)):digest(p) for p in sorted(files.rglob("*")) if p.is_file()},
        "prerequisite_sha256":prerequisite,"frozen_oracle_registration":registration,"frozen_oracle_receipt":proof,
        "physical":physical,"resources":resources,"timing":elapsed(source_clock),
        "comparison_started":False,"automatic_retry":False})
    upload(task,"quartet-stage",receipt)
    emit("full_stage_complete", sha256=digest(receipt), root=str(root))


def main():
    import os
    from clearml import Task
    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics", task_name=NAME,
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,
        output_uri="http://10.100.34.118:8081")
    task.reload()
    assert task.id == os.environ["CLEARML_TASK_ID"] and task.name == NAME
    assert task.data.last_worker == "ubuntu26-2:gpu4,5,6,7"
    assert Path(__file__).read_bytes() == task.data.script.diff.encode()
    assert task.data.to_dict()["container"]["image"].endswith("@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb")
    root = Path("/clearml_agent_cache")/("teacher2027-quartet-stage-"+task.id)
    root.mkdir(mode=0o755)
    files = root/"code"
    for name,value in FILES.items():
        p = files/name
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as stream:
            stream.write(base64.b64decode(value,validate=True))
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(files))
    try:
        run(task,root,files)
    except Exception as exc:
        from stream_registered_archive import write_new
        from pair_platform import upload
        write_new(root/"stage-failure.json", {"task_id":task.id,"error_type":type(exc).__name__,
            "error":str(exc),"automatic_retry":False,"numerical_started":False,"root":str(root)})
        upload(task,"quartet-stage-failure",root/"stage-failure.json")
        raise
    task.close()


if __name__ == "__main__":
    main()
