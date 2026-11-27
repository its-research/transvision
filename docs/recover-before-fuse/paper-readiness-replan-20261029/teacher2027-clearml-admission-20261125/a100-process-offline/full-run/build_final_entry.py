"""Render the one-shot independent final join after the 46 reader receipts exist."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

from build_sequence_entry import ROOT, render

BODY = '''
from types import SimpleNamespace
from clearml import Task
import json, os, sys, hashlib, types, zlib, base64
from pathlib import Path

def load(name):
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(SOURCES[name], "<" + name + ">", "exec"),module.__dict__)
    return module

def main():
    if not __debug__ or sys.platform != "linux":
        raise RuntimeError("Linux with assertions enabled is required")
    gate, stage, final = load("gate"),load("stage"),load("final")
    title="teacher2027 A100 independent final numerical acceptance 46 once"
    task=Task.init(project_name=gate.PROJECT,task_name=title,reuse_last_task_id=False,auto_connect_frameworks=False,
                   auto_connect_arg_parser=False,output_uri="http://10.100.34.118:8081")
    task.reload()
    container=task.data.to_dict()["container"]
    assert task.id==os.environ["CLEARML_TASK_ID"] and task.name==title and task.data.last_worker==gate.WORKER
    assert container["image"]==gate.IMAGE and container["arguments"]==CONFIG["arguments"]
    assert gate.file_sha(Path(__file__))==gate.digest(task.data.script.diff.encode())
    proof,_=gate.registered(CONFIG["binding_task"],CONFIG["binding_entry"],"full-bindings",CONFIG["binding_receipt_sha256"])
    assert proof["task"]==CONFIG["binding_task"] and proof["source_task"]==stage.TASK
    assert proof["handoff_sha256"]==final.HANDOFF_SHA
    code=Path("/teacher2027-code")
    evidence=Path("/teacher2027-evidence")
    inputs=Path("/inputs")
    for path in (code,evidence,inputs):
        assert path.resolve(strict=True)==path and os.statvfs(path).f_flag & os.ST_RDONLY
    bindroot=gate.CACHE/("teacher2027-full-oracle-binding-"+CONFIG["binding_task"])
    assert os.statvfs(bindroot).f_flag & os.ST_RDONLY
    assert code.samefile(bindroot/"code") and evidence.samefile(bindroot/"evidence")
    root=gate.CACHE/"teacher2027-checked-full46-final"
    root.mkdir(mode=0o700)
    rows=base64.b64decode(CONFIG["mapping_b64"])
    assert hashlib.sha256(rows).hexdigest()==CONFIG["mapping_sha256"]
    (root/"mapping.json").write_bytes(rows)
    (root/"receipts").mkdir()
    args=SimpleNamespace(code=code,inputs=inputs,evidence=evidence,receipts=root/"receipts",output=root/"verified",
        mapping=root/"mapping.json",mapping_sha=CONFIG["mapping_sha256"],prerequisite_sha=proof["prerequisite_sha256"])
    try:
        final.join(args, fetch_registered=stage.fetch)
    finally:
        for path in sorted((root/"verified").glob("*")):
            if path.is_file():
                assert task.upload_artifact(path.name,artifact_object=path,wait_on_upload=True,retries=0)
        assert task.upload_artifact("receipt-mapping",artifact_object=root/"mapping.json",wait_on_upload=True,retries=0)
        task.flush(wait_for_uploads=True)
    task.close()

if __name__=="__main__":
    main()
'''


def definition(mapping, binding_receipt):
    assert len(binding_receipt)==64 and all(c in "0123456789abcdef" for c in binding_receipt)
    rows=json.loads(mapping)
    assert len(rows)==46 and len({r["reader_task_id"] for r in rows})==46
    _,spec=render({"mode":"producer","sid":"0010","previous_cleanup":None,"action":{},"admission":{},
                   "bindings_sha256":binding_receipt})
    cfg={"mapping_b64":base64.b64encode(mapping).decode(),"mapping_sha256":hashlib.sha256(mapping).hexdigest(),
         "arguments":spec["arguments"],"binding_task":"5d2133a250ea4ec68294527c88db9d49",
         "binding_entry":"a96a2155f57d12aca43f7055ccdd09013c50f339db356b0166ec3a70247318d3",
         "binding_receipt_sha256":binding_receipt}
    names={"gate":ROOT.parent/"split-diagnostic-run/entry.py","stage":ROOT/"prepare_binding.py","final":ROOT/"join_final.py"}
    packed=base64.b64encode(zlib.compress(json.dumps({n:p.read_text() for n,p in names.items()}).encode(),9)).decode()
    script="import base64, zlib, json\nSOURCES = json.loads(zlib.decompress(base64.b64decode("+repr(packed)+")))\nCONFIG = "+repr(cfg)+"\n"+BODY
    compile(script,"final_teacher2027.py","exec")
    spec.update(name="teacher2027 A100 independent final numerical acceptance 46 once",
                entry_point="final_teacher2027.py",entry_sha256=hashlib.sha256(script.encode()).hexdigest())
    return script,spec


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mapping",type=Path)
    p.add_argument("binding_receipt_sha256")
    p.add_argument("output_dir",type=Path)
    args=p.parse_args()
    script,spec=definition(args.mapping.read_bytes(),args.binding_receipt_sha256)
    args.output_dir.mkdir()
    (args.output_dir/spec["entry_point"]).write_text(script)
    (args.output_dir/"definition.json").write_text(json.dumps(spec,indent=2))
    print(json.dumps(spec))
