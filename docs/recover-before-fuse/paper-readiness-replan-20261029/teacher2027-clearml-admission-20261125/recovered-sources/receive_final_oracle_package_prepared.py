"""Validate and extract the pinned teacher2027 oracle inputs in a fresh directory."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

SHA = "3d4cbe7700a13f18767ec7f7964d1d3bb1fdc46c15872a4c042d6bfa1fd6ee48"
SIZE = 3053823815
MANIFEST_SHA = "cb598a9f7c6216063ca4173fe778e8967bd7d2156ca3a77fe609e2d4b61d6c6a"
COUNT = 32748


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def member_path(name):
    path = PurePosixPath(name)
    assert name and str(path) == name and not path.is_absolute()
    assert ".." not in path.parts and path.parts[0] in {"oracle-namespace", "runner", "inputs"}
    return path


def unpack(package, output, reserve_bytes):
    assert not any(p.is_symlink() for p in (output, *output.parents))
    assert package.is_file() and package.stat().st_size == SIZE and file_sha(package) == SHA
    with tarfile.open(package, "r:gz") as archive:
        members = archive.getmembers()
        assert len(members) == COUNT + 1 and all(m.isfile() for m in members)
        by_name = {m.name: m for m in members}
        assert len(by_name) == len(members)
        manifest_member = by_name.pop("member-sha256.json")
        assert manifest_member.size < 20 * 1024**2
        with archive.extractfile(manifest_member) as stream:
            raw = stream.read()
        assert hashlib.sha256(raw).hexdigest() == MANIFEST_SHA
        expected = json.loads(raw)
        assert expected.keys() == by_name.keys() and len(expected) == COUNT
        for name, member in by_name.items():
            member_path(name)
            assert member.size == expected[name]["bytes"]
        assert shutil.disk_usage(output.parent).free >= sum(m.size for m in members) + reserve_bytes
        output.mkdir()
        for name, member in by_name.items():
            target = output.joinpath(*member_path(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.extractfile(member) as source, target.open("xb") as dest:
                for block in iter(lambda: source.read(4 * 1024**2), b""):
                    digest.update(block)
                    dest.write(block)
            assert target.stat().st_size == member.size and digest.hexdigest() == expected[name]["sha256"]
        assert package.stat().st_size == SIZE and file_sha(package) == SHA
        (output / "member-sha256.json").write_bytes(raw)
        with (output / "receive-proof.json").open("x") as stream:
            json.dump({"package_sha256": SHA, "manifest_sha256": MANIFEST_SHA,
                       "payload_members_verified": COUNT}, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserve-bytes", type=int, required=True)
    args = parser.parse_args()
    assert args.reserve_bytes >= 0
    unpack(args.package, args.output.absolute(), args.reserve_bytes)
