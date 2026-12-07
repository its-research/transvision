"""Verify an indexed rank stream while staging one exact database at a time.

The caller must qualify the full-byte member index, CPU environment, inputs,
and callback. Per-database reports remain provisional until the complete stream
size/SHA and membership checks pass. This module grants no scientific admission.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

from inspect_terminal_storage import safe_name
from bind_semantic_database import digest


class HashedStream:
    def __init__(self, source, size):
        self.source, self.expected = source, size
        self.bytes, self.checksum = 0, hashlib.sha256()

    def read(self, size=-1):
        data = self.source.read(size)
        assert isinstance(data, bytes)
        self.bytes += len(data)
        assert self.bytes <= self.expected
        self.checksum.update(data)
        return data


def write_new(path, value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2)
        stream.write("\n")


def verify_stream(source, index, scratch, callback):
    assert index["all_member_bytes_verified"] is True
    assert re.fullmatch("[0-9a-f]{64}",index["archive_sha256"])
    assert type(index["archive_bytes"]) is int and index["archive_bytes"] > 0
    assert type(index["rank"]) is int and 0 <= index["rank"] < 4
    expected = {r["path"]:r for r in index["members"]}
    assert expected and len(expected) == len(index["members"])
    databases = index["databases"]
    assert databases and {r["path"] for r in databases.values()} == {p for p in expected if p.endswith(".sqlite")}
    for name,row in expected.items():
        parts = safe_name(name).parts
        assert re.fullmatch("[0-9]+",row["sequence_id"])
        assert len(parts) >= 3 and parts[0] == f"rank-{index['rank']}" and parts[1] == row["sequence_id"]
        assert type(row["bytes"]) is int and row["bytes"] >= 0
        assert re.fullmatch("[0-9a-f]{64}",row["sha256"])
    scratch = Path(scratch).absolute()
    assert not scratch.exists() and not any(p.is_symlink() for p in (scratch,*scratch.parents))
    assert shutil.disk_usage(scratch.parent).free > max(r["bytes"] for r in databases.values())
    scratch.mkdir()
    reader = HashedStream(source,index["archive_bytes"])
    seen,files,reports = set(),set(),{}
    stage = "archive-start"
    try:
        with tarfile.open(fileobj=reader,mode="r|gz") as archive:
            for member in archive:
                name = str(safe_name(member.name))
                stage = name
                root = f"rank-{index['rank']}"
                assert name not in seen and (name == root or name.startswith(root+"/"))
                seen.add(name)
                assert member.isfile() or member.isdir()
                if member.isdir():
                    continue
                assert name in expected and member.size == expected[name]["bytes"]
                row = expected[name]
                sequence = row["sequence_id"]
                is_database = name.endswith(".sqlite")
                if is_database:
                    assert sequence not in reports and databases[sequence] == row
                    target = scratch/"current-database.sqlite"
                    assert not target.exists()
                    output = target.open("xb")
                else:
                    output = None
                checksum,size = hashlib.sha256(),0
                try:
                    with archive.extractfile(member) as data:
                        for block in iter(lambda:data.read(1024**2),b""):
                            size += len(block)
                            assert size <= row["bytes"]
                            checksum.update(block)
                            if output is not None:
                                output.write(block)
                finally:
                    if output is not None:
                        output.close()
                assert size == row["bytes"] and checksum.hexdigest() == row["sha256"]
                files.add(name)
                if is_database:
                    report = Path(callback(target,row)).absolute()
                    assert report.is_file() and not any(p.is_symlink() for p in (report,*report.parents))
                    assert report != target and digest(target) == row["sha256"]
                    reports[sequence] = dict(path=str(report),sha256=digest(report),
                                             database_sha256=row["sha256"])
                    write_new(scratch/f"sequence-{sequence}-callback.json",reports[sequence])
                    # Only the newly staged, byte-verified successful database.
                    target.unlink()
        # Tar readers may stop before the physical end of the compressed asset.
        while reader.read(1024**2):
            pass
        assert reader.bytes == index["archive_bytes"] and reader.checksum.hexdigest() == index["archive_sha256"]
        assert files == set(expected) and set(reports) == set(databases)
        assert all(digest(Path(r["path"])) == r["sha256"] for r in reports.values())
        result = dict(rank=index["rank"],archive_sha256=index["archive_sha256"],
                      archive_bytes=reader.bytes,all_archive_and_member_bytes_verified=True,
                      callback_reports=reports,callback_result_semantics_checked=False,
                      qualified_environment_required=True,scientific_acceptance=False)
        write_new(scratch/"archive-stream-verification.json",result)
        return result
    except BaseException as error:
        write_new(scratch/"failure.json",dict(stage=stage,error_type=type(error).__name__,error=str(error),
                  completed_callback_sequences=sorted(reports),
                  current_database_retained=(scratch/"current-database.sqlite").exists(),
                  complete_archive_stream_verified=False,scientific_acceptance=False))
        raise
