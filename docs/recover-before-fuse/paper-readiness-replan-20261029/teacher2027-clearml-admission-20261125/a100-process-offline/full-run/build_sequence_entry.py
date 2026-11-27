"""Render the task definition for one exact sequence and phase. Does not enqueue."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import zlib

ROOT = Path(__file__).resolve().parent
QUEUE = "9350f33af13a448da8339eb7bea52fdf"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
PROD = "rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c"
EXPANDED = "teacher2027-oracle-for-isolated-numeric-00c2ff1dbc6b4c74aa738ca48498f71a/expanded"
FULL = "teacher2027-full-oracle-binding-5d2133a250ea4ec68294527c88db9d49"


def render(config):
    mode, sid = config["mode"], config["sid"]
    assert mode in ("producer", "reader", "cleanup") and re.fullmatch(r"[0-9]{4}", sid)
    if mode == "producer":
        assert {"admission","action","previous_cleanup"} <= config.keys()
    else:
        assert {"producer"} <= config.keys()
    if mode == "cleanup":
        assert "reader" in config
    assert re.fullmatch(r"[0-9a-f]{64}", config["bindings_sha256"])
    sources = {
        "numeric": (ROOT / "numeric.py").read_text(),
        "split_gate": (ROOT.parent / "split-diagnostic-run/entry.py").read_text(),
        "storage": (ROOT.parent.parent / "prepared/low_disk_storage.py").read_text(),
    }
    assert hashlib.sha256(sources["storage"].encode()).hexdigest() == "80a0db4605a19d5a2684b5c6569972097834e4f7073dc8debd06568f0e7a272d"
    payload = base64.b64encode(zlib.compress(json.dumps(sources).encode(), 9)).decode()
    template = (ROOT / "sequence_workflow.py").read_text()
    for marker, value in (("CONFIG = None", "CONFIG = " + repr(config)),
                          ("MODULES = None", "MODULES = json.loads(zlib.decompress(base64.b64decode(" + repr(payload) + ")))")):
        assert template.count(marker) == 1
        template = template.replace(marker, value)
    compile(template, "sequence_workflow.py", "exec")
    cache = "/clearml_agent_cache/"
    host = "/home/ai-admin/.clearml/cache/"
    native = host + PROD
    oracle = host + EXPANDED
    binds = [(native,"/teacher2027-original"), (native,cache+PROD),(native+"/rank-2/0010/sequence-0.sqlite","/sealed.sqlite"),
             (oracle+"/oracle-namespace","/Volumes/Data/test/recover-before-fuse"),(oracle+"/inputs","/inputs"),(oracle,cache+EXPANDED),
             (host+FULL+"/code","/teacher2027-code"),(host+FULL+"/evidence","/teacher2027-evidence"),(host+FULL,cache+FULL)]
    if mode == "reader":
        original = "teacher2027-full-numeric-producer-" + sid
        binds.append((host+original,cache+original))
    flags = ["-e CLEARML_AGENT_FORCE_TASK_INIT=0","-e CLEARML_FILES_HOST=http://10.100.34.118:8081","-e NVIDIA_DRIVER_CAPABILITIES=compute,utility"]
    flags.extend("--mount type=bind,src="+src+",dst="+dst+",readonly" for src,dst in binds)
    spec = {"name":"teacher2027 A100 frozen full numerical "+mode+" "+sid+" once",
            "entry_point":"sequence_workflow.py","entry_sha256":hashlib.sha256(template.encode()).hexdigest(),
            "queue":QUEUE,"image":IMAGE,"arguments":" ".join(flags),"automatic_retry":False}
    return template,spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output_dir",type=Path)
    args=parser.parse_args()
    source,spec=render(json.loads(args.config.read_bytes()))
    args.output_dir.mkdir()
    (args.output_dir/"sequence_workflow.py").write_text(source)
    (args.output_dir/"definition.json").write_text(json.dumps(spec,indent=2))
    print(json.dumps(spec,indent=2))
