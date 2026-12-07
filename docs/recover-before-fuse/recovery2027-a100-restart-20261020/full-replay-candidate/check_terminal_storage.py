"""Archive inspection controls; no SQLite numerical verification."""
import copy
import io
import json
from pathlib import Path
import tarfile
import tempfile

from inspect_terminal_storage import inspect_archive,digest,HERE

checks = {}
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    names = ("state.sqlite","audit.jsonl","predictions.jsonl","receipt.json",
             "plan.json","resources.json","timings.json")
    original = [(f"rank-0/0000/{name}",(name+"\n").encode(),False) for name in names]
    def create(label, members):
        path = root/(label+".tar.gz")
        with tarfile.open(path,"w:gz") as archive:
            for name,payload,link in members:
                info=tarfile.TarInfo(name)
                if link:
                    info.type,info.linkname=tarfile.SYMTYPE,"/tmp/outside"
                else:
                    info.size=len(payload)
                archive.addfile(info,io.BytesIO(payload))
        return path,dict(hash=digest(path),content_size=path.stat().st_size)
    path,registration=create("valid",original)
    result=inspect_archive(path,registration,0,["0000"])
    assert result["all_member_bytes_verified"] is True and len(result["members"])==7
    assert result["total_uncompressed_file_bytes"]==sum(len(data) for _,data,_ in original)
    checks["complete_members_exact_bytes_and_peak_sizing"]=True
    cases={
        "duplicate":original+[original[0]],
        "traversal":[("rank-0/0000/../outside",b"x",False)],
        "symlink":[("rank-0/0000/state.sqlite",b"",True)],
        "wrong_rank":[("rank-1/0000/state.sqlite",b"x",False)],
        "wrong_sequence":[("rank-0/0001/state.sqlite",b"x",False)],
        "missing_database":original[1:],
        "journal":original+[("rank-0/0000/state.sqlite-journal",b"x",False)],
    }
    for label,members in cases.items():
        path,registration=create(label,members)
        try:inspect_archive(path,registration,0,["0000"])
        except AssertionError:checks[label]=True
        else:raise AssertionError(label)
    bad=copy.deepcopy(registration);bad["hash"]="0"*64
    try:inspect_archive(path,bad,0,["0000"])
    except AssertionError:checks["registered_archive_hash_mismatch"]=True
    else:raise AssertionError("registered_archive_hash_mismatch")
report=dict(passed=True,checks=checks,inspector_sha256=digest(HERE/"inspect_terminal_storage.py"),
            scope="Synthetic archive bytes and sizing only",real_full_archives_inspected=0,
            scientific_acceptance=False)
(HERE/"terminal-storage-controls.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
