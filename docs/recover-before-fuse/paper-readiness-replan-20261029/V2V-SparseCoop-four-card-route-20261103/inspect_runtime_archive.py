"""Linux-only full compressed SHA and tar capacity audit; never extracts.

Run on an already authorized, saved runtime archive. No HTTP, SDK, deletion,
dependency installation or model execution. Output is exclusive-created.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import tarfile


def inspect_archive(path, expected_bytes, expected_sha256):
    if platform.system() != "Linux":
        raise ValueError("Linux only; no Mac hashing/decompression")
    if path.is_symlink() or not path.is_file():
        raise ValueError("ordinary saved archive required")
    before = path.stat()
    digest = hashlib.sha256()
    compressed_bytes = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024**2), b""):
            digest.update(block)
            compressed_bytes += len(block)
    if compressed_bytes != expected_bytes or digest.hexdigest() != expected_sha256:
        raise ValueError("original full compressed identity mismatch")
    seen = set()
    regular_bytes = 0
    kinds = dict(files=0, directories=0, symlinks=0, hardlinks=0)
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or member.name in seen:
                raise ValueError("unsafe or duplicate archive member")
            if not name.parts or name.parts[0] not in ("opt", "work"):
                raise ValueError("outside original runtime prefixes")
            seen.add(member.name)
            if member.isfile():
                kinds["files"] += 1
                regular_bytes += member.size
            elif member.isdir():
                kinds["directories"] += 1
            elif member.issym():
                kinds["symlinks"] += 1
            elif member.islnk():
                kinds["hardlinks"] += 1
            else:
                raise ValueError("unsupported runtime member type")
    after = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, key) != getattr(after, key) for key in fields):
        raise ValueError("archive changed during full inspection")
    return dict(compressed_bytes=compressed_bytes, compressed_sha256=expected_sha256,
                archive_members=len(seen), member_types=kinds,
                regular_member_payload_bytes=regular_bytes,
                filesystem_allocated_bytes_measured=False,
                link_targets_and_extraction_safety_qualified=False,
                actual_runtime_or_model_executed=False,
                physical_four_card_qualified=False,
                note="Payload sum excludes filesystem overhead; not sufficient disk admission or extraction permission.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bytes", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_archive(args.archive, args.bytes, args.sha256)
    with args.output.open("x") as target:
        json.dump(report, target, indent=2)
        target.write("\n")


if __name__ == "__main__":
    main()
