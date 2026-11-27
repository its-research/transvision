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
OUT = REF / "0010-frozen-factor-attempt"
IMAGE = "sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
COLLECTOR = "6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98"
ORACLE = r"""
import hashlib, json, sys
from pathlib import Path
root = Path('/Volumes/Data/test/recover-before-fuse')
folder = root/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
assert hashlib.sha256((folder/'collect_final_refit_capacity_teacher.py').read_bytes()).hexdigest() == sys.argv[1]
sys.path.insert(0,str(folder))
from collect_final_refit_capacity_teacher import verify_factors
inputs = Path('/inputs')
plan = json.loads((inputs/'summary.json').read_bytes())
def verified(name):
    spec = plan['verified_assets'][name]
    path = inputs/name
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == spec['sha256']
    assert path.stat().st_size == spec['bytes']
    return path
events = json.loads(verified('events.json').read_bytes())
expected=[]
for rank in range(4):
    with verified(f'predictions-rank{rank}.jsonl').open('rb') as source:
        for line in source:
            row=json.loads(line)
            if row['sequence_id']=='0010':
                assert row['row']==len(expected)
                expected.append(row)
assert len(expected)==plan['factor_rows']['0010']
db=Path('/sealed.sqlite')
with db.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==sys.argv[2]
report=verify_factors(db, expected, events['origin_us_by_sequence']['0010'])
assert report['rows']==len(expected) and report['atol']==report['rtol']==1e-4
print(json.dumps({'sequence':'0010','database_sha256':sys.argv[2],'frozen_collector_sha256':sys.argv[1],'factors':report,'full_numeric_acceptance':False}))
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
        report = json.loads((OUT / "oracle.log").read_text())
        (OUT / "summary.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report),flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        if OUT.exists():
            with (OUT / "failure.log").open("x") as log:
                traceback.print_exc(file=log)
        raise
