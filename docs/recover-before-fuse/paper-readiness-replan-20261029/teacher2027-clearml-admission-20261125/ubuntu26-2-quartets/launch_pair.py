"""Build, dispatch and collect the two explicitly scoped quartet tasks."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zlib

from bind_selected_context import render
from pair_platform import (BASELINE_PIN, CACHE, CODE_ALIAS, EVIDENCE_ALIAS, FILES_URI, HOST_CACHE, IMAGE,
                           INPUT_ALIAS, OPTIMIZED_PIN, ORACLE_ALIAS, PROJECT, QUEUE, WORKER, small_readback)

DIRECTORY = Path(__file__).resolve().parent
ADMISSION = DIRECTORY.parent
FULL = ADMISSION/"a100-process-offline"/"full-run"
NAMES = {"stage":"teacher2027 ubuntu26-2 first quartet source readback once",
         "compare":"teacher2027 ubuntu26-2 first quartet four-process comparison once"}
BASE_ARGS = "-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility"
ARTIFACT = {"stage":("quartet-stage","quartet-stage-failure"),
            "compare":("quartet-comparison","quartet-comparison-failure")}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build_stage(transform=None):
    code = {
        name:(DIRECTORY/name).read_bytes() for name in ("first-quartet.json","pair_platform.py","quartet.py",
                                                       "stage_first_sources.py")}
    code["prepare_binding.py"] = (FULL/"prepare_binding.py").read_bytes()
    code["oracle_stage.py"] = (ADMISSION/"a100-process-offline/stage/probe.py").read_bytes()
    code["stream_registered_archive.py"] = (ADMISSION/"prepared/stream_registered_archive.py").read_bytes()
    for path in sorted((ADMISSION/"recovered-sources").glob("*.py")):
        code[f"recovered-sources/{path.name}"] = path.read_bytes()
    for key in ("prepared/run_teacher2027_low_disk.py","prepared/low_disk_storage.py"):
        code[key] = (ADMISSION/key).read_bytes()
    code["recovered_sources_receiver.py"] = code["recovered-sources/receive_final_oracle_package_prepared.py"]
    historical = json.loads((ADMISSION/"a100-process-offline/5d2133a250ea4ec68294527c88db9d49-full-bindings.json").read_bytes())
    for key in ("final-oracle-handoff.json","summary.json","registered.json"):
        where = FULL if key == "final-oracle-handoff.json" else FULL/"readback"
        code[f"historical/{key}"] = (where/key).read_bytes()
    for key, digest in historical["registered_code_sha256"].items():
        if key != "numeric.py":
            assert sha(code[key]) == digest, key
    core = (FULL/"numeric.py").read_bytes()
    code["baseline.py"] = core
    code["optimized.py"] = render(core, code["prepared/run_teacher2027_low_disk.py"]).encode()
    assert sha(code["baseline.py"]) == BASELINE_PIN and sha(code["optimized.py"]) == OPTIMIZED_PIN
    template = (DIRECTORY/"pair_stage.py").read_text()
    if transform:
        template, code = transform(template, code)
    bundle = {key:base64.b64encode(raw).decode() for key,raw in code.items()}
    # Inline compressed bytes to stay well below the ClearML script size limit.
    packed = base64.b64encode(zlib.compress(json.dumps(bundle,separators=(",",":")).encode(),9)).decode()
    assert template.count("FILES = None") == 1
    text = template.replace("FILES = None", "import zlib\nFILES = json.loads(zlib.decompress(base64.b64decode(" + repr(packed) + ")))")
    compile(text,"pair_stage.py","exec")
    for key,raw in code.items():
        if key.endswith(".py"):
            compile(raw,key,"exec")
    return text,BASE_ARGS


def read_journal(phase, directory=DIRECTORY):
    return json.loads((directory/f"pair-{phase}-submission.json").read_bytes())


def save(path, data, initial=False):
    target = path if initial else path.with_suffix(".tmp")
    with target.open("x") as stream:
        json.dump(data,stream,indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    if not initial:
        os.replace(target,path)


def stage_for_comparison(directory=DIRECTORY, worker=WORKER):
    record = json.loads((directory/"pair-stage-readback.json").read_bytes())
    stage = record["report"]
    registered = read_journal("stage", directory)
    assert registered["task"] == stage["task_id"] and record["task"] == stage["task_id"]
    assert stage["worker"] == worker and stage["comparison_started"] is False
    assert re.fullmatch("[a-f0-9]{32}",stage["task_id"])
    assert record["registration"]["sha256"] and record["entry_sha256"] == registered["entry_sha256"]
    root = CACHE/("teacher2027-quartet-stage-"+stage["task_id"])
    expected = {"code":root/"code","evidence":root/"evidence","inputs":root/"expanded/inputs",
                "oracle_namespace":root/"expanded/oracle-namespace",
                "production":root/"sources/rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c"}
    assert stage["paths"] == {key:str(value) for key,value in expected.items()}
    assert set(stage["source_readback"]["sources"]) == {"0025","0033","0016","0018"}
    return record,expected


def build_comparison(*, directory=DIRECTORY, worker=WORKER, host_cache=HOST_CACHE, template_transform=None):
    record,paths = stage_for_comparison(directory, worker)
    config = {"stage_task":record["task"],"stage_entry_sha256":record["entry_sha256"],
              "stage_sha256":record["registration"]["sha256"],"code_sha256":record["report"]["code_files_sha256"],
              "paths":record["report"]["paths"]}
    isolated = {name:(DIRECTORY/name).read_text() for name in ("isolation_gate.py","measure_child.py")}
    filter_raw = (ADMISSION/"a100-process-offline/split-gate/restrict_child.py").read_bytes()
    assert sha(filter_raw) == "263833786c9f4d24c740bdfe764e507707af1409534c94e936ce108c899118cf"
    filter_text = filter_raw.decode()
    mount_test = 'fields[fields.index("-") + 1] == "xfs"'
    assert filter_text.count(mount_test) == 1
    alias_roots = [str(path) for path in (CACHE/paths["production"].name, CODE_ALIAS, EVIDENCE_ALIAS, ORACLE_ALIAS, INPUT_ALIAS)]
    filter_text = filter_text.replace(mount_test,
        f'''fields[fields.index("-") + 1] in {{"ext4", "xfs"}} and str(dest) in {tuple(alias_roots)!r}''')
    isolated["quartet_restrict.py"] = filter_text
    template = (DIRECTORY/"pair_compare.py").read_text()
    if template_transform:
        template = template_transform(template)
    for key,value in (("CONFIG",config),("ISOLATION",isolated)):
        assert template.count(key+" = None") == 1
        template = template.replace(key+" = None",key+" = "+repr(value))
    bindings = {"production":CACHE/paths["production"].name,"code":CODE_ALIAS,"evidence":EVIDENCE_ALIAS,
                "oracle_namespace":ORACLE_ALIAS,"inputs":INPUT_ALIAS}
    binds = [(host_cache/path.relative_to(CACHE),bindings[name]) for name,path in paths.items()]
    # Seal the full stage cache alias too, so data cannot be changed via its original path.
    stage_root = paths["code"].parent
    binds.append((host_cache/stage_root.relative_to(CACHE),stage_root))
    args = BASE_ARGS+" "+" ".join(f"--mount type=bind,src={src},dst={dst},readonly" for src,dst in binds)
    for key,raw in isolated.items():
        compile(raw,key,"exec")
    compile(template,"pair_compare.py","exec")
    return template,args


def dispatch(phase, source, args, *, directory=DIRECTORY, worker=WORKER, queue=QUEUE, check_idle=None, title=None):
    from clearml import Task
    from dispatch_preflight import idle

    check_idle = check_idle or idle
    path = directory/f"pair-{phase}-submission.json"
    assert not path.exists(), "the one-shot task already has a durable intent"
    name = title or NAMES[phase]
    check_idle(title=name)
    state = {"task":None, "entry_sha256":sha(source.encode()),"entry_point":f"pair_{phase}.py","bytes":len(source.encode()),
             "queue":queue,"worker":worker,"state":"create_requested","automatic_retry":False}
    save(path,state,initial=True)
    task = Task.create(project_name=PROJECT, task_name=name, task_type=Task.TaskTypes.data_processing)
    state.update(task=task.id,state="created")
    save(path,state)
    task.set_script(repository="",working_dir=".",entry_point=state["entry_point"],diff=source,binary="python")
    task.set_packages(["clearml==2.1.5"])
    task.set_base_docker(docker_image=IMAGE,docker_arguments=args)
    task.output_uri = FILES_URI
    task.reload()
    container = task.data.to_dict()["container"]
    assert task.name == name and task.data.script.diff == source and task.data.script.entry_point == state["entry_point"]
    assert (container["image"],container["arguments"]) == (IMAGE,args)
    state["state"] = "registered"
    save(path,state)
    check_idle(task.id,title=name)
    state["state"] = "enqueue_requested"
    save(path,state)
    Task.enqueue(task,queue_id=queue)
    state["state"] = "submitted"
    save(path,state)
    return state


def collect(phase, *, directory=DIRECTORY, worker=WORKER, artifact_keys=None):
    from clearml import Task

    state = read_journal(phase, directory)
    task = Task.get_task(task_id=state["task"])
    status = str(task.status)
    current = {"task":task.id,"status":status,"worker":task.data.last_worker,"artifacts":list(task.artifacts)}
    assert sha(task.data.script.diff.encode()) == state["entry_sha256"]
    if status not in {"completed","failed","stopped"}:
        return current
    assert task.data.last_worker == worker
    key = (artifact_keys or ARTIFACT[phase])[0 if status == "completed" else 1]
    if key not in task.artifacts:
        return current
    if phase == "compare":
        artifacts = task.artifacts
        raw_summary = directory/f"pair-compare-registered-{task.id}.json"
        if not raw_summary.exists():
            small_readback(task,key,artifacts[key].hash,raw_summary,status=status)
        raw = raw_summary.read_bytes()
        assert sha(raw) == artifacts[key].hash and len(raw) == artifacts[key].size
        summary = json.loads(raw)
        for item in summary.get("evidence", []):
            assert re.fullmatch(r"[a-z0-9-]+",item["key"])
            evidence = directory/f"pair-compare-{item['key']}-{task.id}.json"
            if not evidence.exists():
                small_readback(task,item["key"],item["sha256"],evidence,status=status)
            assert sha(evidence.read_bytes()) == item["sha256"] and evidence.stat().st_size == item["bytes"]
    else:
        raw_summary = directory/f"pair-{phase}-{status}-{task.id}.json"
        if not raw_summary.exists():
            small_readback(task,key,task.artifacts[key].hash,raw_summary,status=status)
        raw = raw_summary.read_bytes()
        assert sha(raw) == task.artifacts[key].hash and len(raw) == task.artifacts[key].size
        summary = json.loads(raw)
        if phase == "stage" and status == "completed":
            native = directory/f"pair-native-readback-{task.id}.json"
            pin = summary["source_readback_sha256"]
            if not native.exists():
                small_readback(task,"quartet-native-source-readback",pin,native,status=status)
            payload = native.read_bytes()
            assert sha(payload) == task.artifacts["quartet-native-source-readback"].hash == pin
            assert json.loads(payload) == summary["source_readback"]
            plan = json.loads((DIRECTORY/"first-quartet.json").read_bytes())
            sources = summary["source_readback"]["sources"]
            assert set(sources) == set(plan["order"])
            for sid,row in sources.items():
                entry = plan["archives"][sid]
                assert (row["archive_bytes"],row["archive_sha256"]) == (entry["bytes"],entry["sha256"])
                assert len(row["members"]) == 7 and row["raw_eof_verified"] is row["gzip_eof_verified"] is True
    assert summary["task_id"] == task.id
    result = dict(current,entry_sha256=state["entry_sha256"],report=summary,
                  registration={"key":key,"bytes":len(raw),"sha256":sha(raw)})
    path = directory/f"pair-{phase}-readback.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        save(path,result,initial=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tuple(NAMES))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build",action="store_true")
    group.add_argument("--submit",action="store_true")
    group.add_argument("--collect",action="store_true")
    control = parser.parse_args()
    if control.collect:
        result = collect(control.phase)
    else:
        source,args = (build_stage if control.phase == "stage" else build_comparison)()
        result = dispatch(control.phase,source,args) if control.submit else {"bytes":len(source.encode()),"sha256":sha(source.encode())}
    print(json.dumps(result,indent=2,allow_nan=False))
