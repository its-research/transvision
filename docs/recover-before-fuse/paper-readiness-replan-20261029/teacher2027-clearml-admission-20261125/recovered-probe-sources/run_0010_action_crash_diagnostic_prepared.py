"""Use a transient 0010 database, verified against the original seal, for the frozen factor check."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import traceback

from clearml import Task
from seal_readback_once_prepared import small, stream
from stream_archive_verifier_prepared import HashedStream

ROOT = Path(__file__).resolve().parent
SEAL = "637574c1d1c04e148462509b44f17d08"
SEQ = "0010"
REF = ROOT / "final-acceptance-reference-inputs-once"
OUT = REF / "0010-frozen-action-crash-diagnostic-once"
IMAGE = "sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
COLLECTOR = "6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98"
ORACLE = r"""
import hashlib, json, sys
from pathlib import Path
root = Path('/Volumes/Data/test/recover-before-fuse')
folder = root/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(folder/'accept_final_refit_capacity_teacher.py') == '12157ddf3ee7abb5d6f2f66843cbc431a5eabb267dbc276fd28ef76cab95bb67'
sys.path.insert(0,str(folder))
from accept_final_refit_capacity_teacher import modules
driver, refs = modules()
assert refs['fresh'].ATOL == refs['fresh'].RTOL == 1e-8
assert refs['trajectory'].numeric.ATOL == refs['trajectory'].numeric.RTOL == 1e-8
ck=root/'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint'
admission=refs['cache203'].CacheAdmission(2027,ck)
assert admission.binding['final_model_sha256']=='026e46047d8c92d2fccbbcc9017ba362f7047cbe40b88ec85b91a9ac15d113b6'
db=Path('/sealed.sqlite')
assert sha(db)==sys.argv[2]
import faulthandler
faulthandler.enable(all_threads=True)
action=refs['action']
action_file=Path(action.__file__).resolve()
tree=__import__('ast').parse(action_file.read_bytes())
fn=next(node for node in tree.body if isinstance(node,__import__('ast').FunctionDef) and node.name=='verify_database')
line=next(node.lineno for node in __import__('ast').walk(fn) if isinstance(node,__import__('ast').Assign) and any(isinstance(t,__import__('ast').Name) and t.id=='value' for t in node.targets))
def trace_action(frame,event,arg):
    if event=='call':
        return trace_action if frame.f_code is action.verify_database.__code__ else None
    if event=='line' and frame.f_lineno==line:
        scope=frame.f_locals
        print(json.dumps({'stage':'action_component_enter','event_ordinal':scope['ordinal'],'component':scope['summary']['component']}),flush=True)
    return trace_action
sys.settrace(trace_action)
try:
    result=action.verify_database(db,sys.argv[2],lambda value: print(json.dumps(value),flush=True))
finally:
    sys.settrace(None)
assert result['events']==124
assert result['capacity_undecided_counted_as_optimal'] is False
assert sha(db)==sys.argv[2]
print(json.dumps({'sequence':'0010','database_sha256':sys.argv[2],'action':result,'action_diagnostic_completed':True}),flush=True)
"""

def main():
    task = Task.get_task(task_id=SEAL)
    assert str(task.status) == "completed"
    seal_root = ROOT / f"seal-readback-{SEAL}"
    proof = small(task.artifacts[f"proof-{SEQ}"])
    assert proof == (seal_root / f"proof-{SEQ}.json").read_bytes()
    evidence = json.loads(proof)
    assert evidence["sequence_id"] == SEQ
    earlier = json.loads((seal_root / "summary.json").read_bytes())
    asset = task.artifacts[f"sequence-{SEQ}"]
    assert earlier["complete11"] and earlier["sequences"][SEQ]["complete_eof"]
    assert earlier["sequences"][SEQ]["sha256"] == evidence["archive_sha256"] == asset.hash
    assert earlier["sequences"][SEQ]["bytes"] == evidence["archive_bytes"] == asset.size
    files = evidence["files"]
    db_info = files["sequence-0.sqlite"]
    factor = json.loads((REF/"0010-frozen-factor-attempt/summary.json").read_text())
    assert factor["database_sha256"] == db_info["sha256"] and factor["factors"]["rows"] == 1680
    need = db_info["bytes"] + 2 * 1024**3
    assert shutil.disk_usage("/dev/shm").free >= need
    mem = next(int(row.split()[1])*1024 for row in Path("/proc/meminfo").read_text().splitlines()
               if row.startswith("MemAvailable:"))
    assert mem >= need + 6 * 1024**3
    OUT.mkdir()
    with tempfile.TemporaryDirectory(prefix="teacher2027-0010-", dir="/dev/shm") as tmp:
        db = Path(tmp) / "sequence-0.sqlite"
        reader = HashedStream(stream(asset))
        seen = set()
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                name = member.name
                assert PurePosixPath(name).parts == (name,) and member.isfile()
                assert name in files and name not in seen and member.size == files[name]["bytes"]
                seen.add(name)
                h = hashlib.sha256()
                with archive.extractfile(member) as source:
                    if name == db.name:
                        with db.open("xb") as sink:
                            for block in iter(lambda: source.read(8*1024**2), b""):
                                h.update(block)
                                sink.write(block)
                    else:
                        for block in iter(lambda: source.read(8*1024**2), b""):
                            h.update(block)
                assert h.hexdigest() == files[name]["sha256"]
        reader.drain()
        assert seen == files.keys() and reader.size == asset.size and reader.h.hexdigest() == asset.hash
        (OUT / "byte-proof.json").write_text(json.dumps({"archive":asset.hash,"members":len(seen),"database":db_info}))
        cmd = ["docker", "run", "-i", "--rm", "--pull=never", "--network=none", "--read-only",
               "--user", f"{os.getuid()}:{os.getgid()}", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "--mount", f"type=bind,src={REF}/oracle-namespace,dst=/Volumes/Data/test/recover-before-fuse,readonly",
               "--mount", f"type=bind,src={REF},dst=/inputs,readonly",
               "--mount", f"type=bind,src={db},dst=/sealed.sqlite,readonly",
               "--entrypoint", "python3", IMAGE, "-", COLLECTOR, db_info["sha256"]]
        with (OUT / "oracle.log").open("x") as log:
            subprocess.run(cmd, input=ORACLE, text=True, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = json.loads((OUT / "oracle.log").read_text().splitlines()[-1])
        assert report["action_diagnostic_completed"] is True
        (OUT / "summary.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({"sequence":SEQ,"action_diagnostic_completed":True}),flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        if OUT.exists():
            with (OUT / "failure.log").open("x") as log:
                traceback.print_exc(file=log)
        raise
