"""Stage a registered archive without keeping a local compressed copy.

Call only in an admitted remote ClearML preparation stage. The caller supplies
the complete registered archive identity and exact member manifest, obtained
through the source-bound readback contract. This module does no HTTP or task
dispatch. A failed/incomplete directory is never admitted or retried in place.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile

CHUNK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_name(name):
    p = PurePosixPath(name)
    require(bool(name) and not p.is_absolute() and p.as_posix() == name
            and all(part not in (".", "..") for part in p.parts), "unsafe archive path")
    return p


class DigestReader:
    def __init__(self, source, expected_bytes):
        self.source, self.limit = source, expected_bytes
        self.count, self.digest = 0, hashlib.sha256()

    def read(self, amount=-1):
        # Never allow unbounded buffering, even when the upstream asks for all.
        amount = min(CHUNK, self.limit + 1 - self.count,
                     CHUNK if amount is None or amount < 0 else amount)
        require(amount >= 0, "archive exceeded registered size")
        chunk = self.source.read(amount)
        require(isinstance(chunk, bytes), "binary stream required")
        self.count += len(chunk)
        require(self.count <= self.limit, "archive exceeded registered size")
        self.digest.update(chunk)
        return chunk


class StrictTarInfo(tarfile.TarInfo):
    @classmethod
    def fromtarfile(cls, archive):
        try:
            return super().fromtarfile(archive)
        except (tarfile.InvalidHeaderError, tarfile.TruncatedHeaderError) as exc:
            # ignore_zeros otherwise also silently skips malformed NONZERO
            # headers or short trailing blocks. Only real zero blocks may skip.
            raise ValueError("invalid or truncated tar header") from exc


def write_new(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def stage_archive(source, destination, *, registered, members):
    """Read to gzip AND raw EOF, verify all members, retain only expanded files.

    `members` maps exact archive paths to {bytes, sha256}. Directory entries may
    only be ancestors of expected files. No extraction helpers, links, extra
    files, duplicate names or overwrite are allowed. `destination` must not exist.
    """
    require(type(registered.get("bytes")) is int and registered["bytes"] > 0,
            "missing complete registered archive size")
    require(re.fullmatch(r"[a-f0-9]{64}", registered.get("sha256", "")) is not None,
            "missing complete registered archive SHA")
    require(bool(members), "complete member manifest required")
    directories = set()
    for name, spec in members.items():
        path = safe_name(name)
        require(path.parts[0] not in {"stream-attempt.json", "stream-complete.json", "stream-failure.json"},
                "member conflicts with readback evidence")
        directories.update(str(p) for p in path.parents if str(p) != ".")
        require(type(spec.get("bytes")) is int and spec["bytes"] >= 0
                and re.fullmatch(r"[a-f0-9]{64}", spec.get("sha256", "")), "bad member identity")
    destination = Path(destination).absolute()
    require(destination.parent.resolve(strict=True) == destination.parent,
            "destination parent alias rejected")
    destination.mkdir(exist_ok=False)
    write_new(destination / "stream-attempt.json", {"registered": registered,
              "expected_members": len(members), "automatic_retry": False,
              "compressed_copy_retained": False})
    raw = DigestReader(source, registered["bytes"])
    seen, directory_entries, records = set(), set(), {}
    try:
        with gzip.GzipFile(fileobj=raw, mode="rb") as decoded:
            # Continue across tar padding to EOF so hidden extra tar members are
            # rejected and gzip CRC/truncation is checked, including concatenation.
            with tarfile.open(fileobj=decoded, mode="r|", ignore_zeros=True,
                              tarinfo=StrictTarInfo) as archive:
                for member in archive:
                    name = member.name.rstrip("/") if member.isdir() else member.name
                    safe_name(name)
                    if member.isdir():
                        require(member.size == 0, "directory payload is not permitted")
                        require(name in directories and name not in directory_entries,
                                "unexpected or duplicate directory")
                        directory_entries.add(name)
                        continue
                    require(member.isfile() and not member.issparse(), "only plain regular files allowed")
                    require(name in members and name not in seen, "unexpected or duplicate file")
                    spec = members[name]
                    require(member.size == spec["bytes"], "member size differs from manifest")
                    path = destination / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    require(path.parent.resolve(strict=True) == path.parent, "member parent alias")
                    digest, count = hashlib.sha256(), 0
                    with archive.extractfile(member) as inp, path.open("xb") as out:
                        while chunk := inp.read(CHUNK):
                            count += len(chunk)
                            require(count <= spec["bytes"], "member overflow")
                            digest.update(chunk)
                            out.write(chunk)
                        out.flush()
                        os.fsync(out.fileno())
                    require(count == spec["bytes"] and digest.hexdigest() == spec["sha256"],
                            "incomplete or corrupt member")
                    seen.add(name)
                    records[name] = {"bytes": count, "sha256": digest.hexdigest()}
            while decoded.read(CHUNK):
                pass
        while raw.read(CHUNK):
            pass
        require(raw.count == registered["bytes"] and raw.digest.hexdigest() == registered["sha256"],
                "incomplete or corrupt registered archive")
        require(seen == set(members), "missing registered members")
        result = {"complete_byte_readback": True, "archive_bytes": raw.count,
                  "archive_sha256": raw.digest.hexdigest(), "members": records,
                  "gzip_eof_verified": True, "raw_eof_verified": True,
                  "compressed_copy_retained": False, "automatic_retry": False}
        write_new(destination / "stream-complete.json", result)
        return result
    except Exception as exc:
        write_new(destination / "stream-failure.json", {"complete_byte_readback": False,
                  "archive_bytes_read": raw.count, "members_verified": sorted(seen),
                  "error": type(exc).__name__ + ": " + str(exc), "automatic_retry": False})
        raise
