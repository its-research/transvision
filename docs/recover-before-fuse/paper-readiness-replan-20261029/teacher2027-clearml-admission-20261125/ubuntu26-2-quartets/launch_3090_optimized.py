"""Stage the first quartet on the 3090 rear cards and run only the optimized oracle."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import launch_pair
from dispatch_preflight import get

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT/"3090-optimized"
HOST = "10.100.34.27-3090"
WORKER = HOST+":gpu4,5,6,7"
QUEUE = "a42b106a00ce4ac09a42454df7541e89"
HOST_CACHE = Path("/ssd/.clearml/cache")
NAMES = {"stage":"teacher2027 3090 first quartet source readback once",
         "compare":"teacher2027 3090 first quartet optimized four-process run once"}
REAR_UUIDS = {
    "GPU-84d80f6f-4695-cab6-ed30-d49d58b6d2af",
    "GPU-e89446be-bd2f-592b-c78b-6f640b0aa68d",
    "GPU-a5667d94-e6fd-033a-9c32-91f5e832c1df",
    "GPU-5d86834e-73a4-ba8c-acbf-55ba103f83e2",
}
ARTIFACTS = ("quartet-optimized","quartet-optimized-failure")


def change(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old,new)


def stage_for_3090(template, code):
    template = change(template, launch_pair.NAMES["stage"], NAMES["stage"])
    template = change(template,'task.data.last_worker == "ubuntu26-2:gpu4,5,6,7"',f"task.data.last_worker == {WORKER!r}")
    template = change(template,"preflight.data.last_worker == WORKER",'preflight.data.last_worker == "ubuntu26-2:gpu4,5,6,7"')
    template = change(template,'needed = plan["additional_disk_bytes"] + plan["derived_payload_bytes"] + 4*GIB',
                      'needed = plan["additional_disk_bytes"]')
    platform = code["pair_platform.py"].decode()
    platform = change(platform,'WORKER = "ubuntu26-2:gpu4,5,6,7"',f"WORKER = {WORKER!r}")
    platform = change(platform,'QUEUE = "fba9d89ec29e485a9f35df12dd7639ad"',f"QUEUE = {QUEUE!r}")
    platform = change(platform,'HOST_CACHE = Path("/root/.clearml/cache")',f"HOST_CACHE = Path({str(HOST_CACHE)!r})")
    platform = change(platform,'row["id"].startswith("ubuntu26-2:")',f'row["id"].startswith({HOST+":"!r})')
    platform = change(platform,"    allowed = {row[0] for row in gpus}",
                      "    allowed = {row[0] for row in gpus}\n    assert allowed == set("+repr(sorted(REAR_UUIDS))+"), allowed")
    code["pair_platform.py"] = platform.encode()
    plan = json.loads(code["first-quartet.json"])
    plan.update(worker=WORKER,queue_id=QUEUE)
    code["first-quartet.json"] = (json.dumps(plan,indent=2)+"\n").encode()
    return template,code


def optimized_template(template):
    template = change(template, launch_pair.NAMES["compare"], NAMES["compare"])
    template = change(template,'cache_admission(2*plan["derived_payload_bytes"]+8*GIB,4,36*GIB)',
                      'cache_admission(plan["derived_payload_bytes"]+4*GIB,4,36*GIB)')
    left = '    baseline,first = compare_phase('
    right = '\n\ndef main():'
    assert template.count(left) == template.count(right) == 1
    start = template.index(left)
    tail = template.index(right,start)
    only = '''    reports,optimized = compare_phase(task,"optimized",root,stage,controls,production,plan,evidence)
    assert set(reports) == set(plan["order"])
    result = root/"optimized.json"
    write_new(result,{"task_id":task.id,"worker":WORKER,"source_stage":upstream,"sequences":plan["order"],
        "processes":4,"semantic_atol":1e-8,"semantic_rtol":1e-8,"factor_atol":1e-4,"factor_rtol":1e-4,
        "optimized":optimized,"whole_run_wall":elapsed(clock),"evidence":evidence,
        "full46_accepted":False,"automatic_retry":False})
    upload(task,"quartet-optimized",result)
    emit("quartet_optimized_completed",report_sha256=digest(result))
'''
    template = template[:start]+only+template[tail:]
    template = change(template,'upload(task,"quartet-comparison-failure",proof)', 'upload(task,"quartet-optimized-failure",proof)')
    return template


def idle(own=None,*,title):
    rows = get("workers","get_all",{})["workers"]
    waiting = [w for w in rows if not w.get("task") and QUEUE in {q["id"] for q in w["queues"]}]
    if [w["id"] for w in waiting] != [WORKER]:
        raise RuntimeError("3090 rear worker unavailable or another worker can take the same queue")
    age = datetime.now(timezone.utc) - datetime.fromisoformat(waiting[0]["last_report_time"])
    if not 0 <= age.total_seconds() <= 120:
        raise RuntimeError("stale worker observation")
    for row in rows:
        if row["id"].startswith(HOST+":") and row.get("task"):
            match = re.fullmatch(re.escape(HOST)+r":gpu([0-9,]+)",row["id"])
            if not match or set(match[1].split(",")) & {"4","5","6","7"}:
                raise RuntimeError("overlapping worker activity")
    queues = [q for q in get("queues","get_all",{})["queues"] if q["name"] in {"GPU4-3090","GPU8-3090","GPU3-3090"}]
    if not any(q["id"]==QUEUE for q in queues) or any(q.get("entries") for q in queues):
        raise RuntimeError("pending competing 3090 work")
    matches = get("tasks","get_all",{"name":"^"+re.escape(title)+"$","only_fields":["id"]})["tasks"]
    if {row["id"] for row in matches} != ({own} if own else set()):
        raise RuntimeError("task already registered or not bound to this intent")


def build(phase):
    if phase == "stage":
        return launch_pair.build_stage(stage_for_3090)
    return launch_pair.build_comparison(directory=DIRECTORY,worker=WORKER,host_cache=HOST_CACHE,
                                        template_transform=optimized_template)


def submit(phase):
    source,args = build(phase)
    DIRECTORY.mkdir(exist_ok=True)
    return launch_pair.dispatch(phase,source,args,directory=DIRECTORY,worker=WORKER,queue=QUEUE,
                                check_idle=idle,title=NAMES[phase])


def collect(phase):
    return launch_pair.collect(phase,directory=DIRECTORY,worker=WORKER,
                               artifact_keys=ARTIFACTS if phase=="compare" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=tuple(NAMES))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--submit",action="store_true")
    mode.add_argument("--collect",action="store_true")
    args = parser.parse_args()
    if args.submit:
        out = submit(args.phase)
    elif args.collect:
        out = collect(args.phase)
    else:
        source,flags = build(args.phase)
        out = {"worker":WORKER,"bytes":len(source.encode()),"entry_sha256":launch_pair.sha(source.encode())}
    print(json.dumps(out,indent=2,allow_nan=False))
