"""Stream transport/failure retention controls, with stubbed semantic callback."""
import copy
import io
import json
from pathlib import Path
import tarfile
import tempfile

from inspect_terminal_storage import inspect_archive,digest,HERE
from verify_indexed_archive import verify_stream

checks = {}
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp).resolve()
    names=("state.sqlite","audit.jsonl","predictions.jsonl","receipt.json","plan.json","resources.json","timings.json")
    members=[(f"rank-0/{sid}/{name}",(sid+":"+name).encode(),False)
             for sid in ("0000","0001") for name in names]
    def archive(values):
        wire=io.BytesIO()
        with tarfile.open(fileobj=wire,mode="w:gz") as target:
            for name,data,link in values:
                info=tarfile.TarInfo(name)
                if link:info.type,info.linkname=tarfile.SYMTYPE,"/tmp/outside"
                else:info.size=len(data)
                target.addfile(info,io.BytesIO(data))
        return wire.getvalue()
    wire=archive(members);source=root/"source.tar.gz";source.write_bytes(wire)
    index=inspect_archive(source,dict(hash=digest(source),content_size=len(wire)),0,["0000","0001"])
    def callback(path,row):
        assert digest(path)==row["sha256"]
        report=path.parent/("report-"+row["sequence_id"]+".json")
        report.write_text(json.dumps({"database_sha256":row["sha256"],"semantic_callback_stub":True}))
        return report
    result=verify_stream(io.BytesIO(wire),index,root/"success",callback)
    assert result["all_archive_and_member_bytes_verified"] is True
    assert len(result["callback_reports"])==2 and result["scientific_acceptance"] is False
    assert not (root/"success/current-database.sqlite").exists()
    checks["two_databases_sequential_stream_and_full_bytes"]=True
    def rejected(label,data,changed=index,cb=callback):
        scratch=root/label
        try:verify_stream(io.BytesIO(data),changed,scratch,cb)
        except (AssertionError,ValueError,tarfile.TarError,EOFError):
            assert json.loads((scratch/"failure.json").read_text())["complete_archive_stream_verified"] is False
            checks[label]=True
        else:raise AssertionError(label)
    bad=copy.deepcopy(index);bad["archive_sha256"]="0"*64
    rejected("wrong_outer_sha_after_provisional_reports",wire,bad)
    assert (root/"wrong_outer_sha_after_provisional_reports/report-0000.json").exists()
    bad=copy.deepcopy(index);bad["members"][0]["sha256"]="0"*64;bad["databases"]["0000"]=bad["members"][0]
    rejected("bad_database_member_sha",wire,bad)
    assert (root/"bad_database_member_sha/current-database.sqlite").exists()
    def interrupted(path,row):raise ValueError("retain interrupted database")
    rejected("interrupted_callback",wire,cb=interrupted)
    assert (root/"interrupted_callback/current-database.sqlite").exists()
    for label,values in (
        ("duplicate_member",members+[members[0]]),
        ("missing_member",members[:-1]),
        ("traversal",[("rank-0/0000/../outside",b"x",False)]),
        ("symlink",[("rank-0/0000/state.sqlite",b"",True)]),
    ):
        data=archive(values);altered=root/(label+".tar.gz");altered.write_bytes(data)
        changed=dict(index,archive_bytes=len(data),archive_sha256=digest(altered))
        rejected(label,data,changed)
    assert source.read_bytes()==wire
report=dict(passed=True,checks=checks,source_sha256=digest(HERE/"verify_indexed_archive.py"),
            semantic_callback_stubbed=True,actual_CPU_environment_admitted=False,
            real_archives_processed=0,scientific_acceptance=False)
(HERE/"indexed-archive-controls.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
