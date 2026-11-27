"""Run the frozen 0010 action diagnostic in an externally supervised offline worker.

The ClearML supervisor must establish admission and collect both output streams
and the true process wait status. A successful action is diagnostic evidence only.
"""
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

DATABASE = Path("/teacher2027-original/rank-2/0010/sequence-0.sqlite")
DATABASE_BYTES = 6011363328
DATABASE_SHA = "9eb5b4517c3cea4879949540f8d0ae9c59c693cde671c04aa600b15ce914f9e0"
COLLECTOR_SHA = "6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98"
ORACLE_SHA = "3ca3dc3a835561fceafdde2f439044101e21921d85fbae99d4e2f857203c5a09"
FROZEN = Path("/Volumes/Data/test/recover-before-fuse")
CHECKPOINT = FROZEN / "artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint"
CHECKPOINT_SHA = "d8e0232501883401c70e66b3742ea1a1630f1405ed6faa28e800afbdabe84a3c"

# Exact ORACLE string from the recovered historical diagnostic source.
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


def log(**record):
    print(json.dumps(record, allow_nan=False, sort_keys=True), flush=True)


def main():
    if sys.platform != "linux" or not __debug__:
        raise RuntimeError("Linux with Python assertions enabled is required")
    faulthandler.enable(all_threads=True)
    import sqlite3

    log(stage="0010_action_preflight", python=sys.version, sqlite=sqlite3.sqlite_version,
        stack_bytes=resource.getrlimit(resource.RLIMIT_STACK), database=str(DATABASE))
    for path in (DATABASE, CHECKPOINT):
        if not os.statvfs(path).f_flag & os.ST_RDONLY:
            raise RuntimeError(f"Read-only mount required for {path}")
    if DATABASE.stat().st_size != DATABASE_BYTES:
        raise ValueError("Database byte count mismatch")
    with CHECKPOINT.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT_SHA:
            raise ValueError("Checkpoint hash mismatch")
    if hashlib.sha256(ORACLE.encode()).hexdigest() != ORACLE_SHA:
        raise ValueError("Frozen diagnostic hash mismatch")
    original = "db=Path('/sealed.sqlite')"
    if ORACLE.count(original) != 1:
        raise ValueError("Ambiguous database path substitution")
    executable = ORACLE.replace(original, f"db=Path({str(DATABASE)!r})")
    sys.argv = [sys.argv[0], COLLECTOR_SHA, DATABASE_SHA]
    log(stage="0010_action_start", source_oracle_sha256=ORACLE_SHA,
        adapted_oracle_sha256=hashlib.sha256(executable.encode()).hexdigest(),
        checkpoint_sha256=CHECKPOINT_SHA, expected_database_sha256=DATABASE_SHA)
    exec(compile(executable, "<frozen-0010-action>", "exec"), {"__name__": "__main__"})


if __name__ == "__main__":
    main()
