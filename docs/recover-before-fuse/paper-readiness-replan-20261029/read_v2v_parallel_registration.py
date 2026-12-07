"""Read and verify the registered per-unit outcomes from a ClearML replay batch."""
import hashlib
import json


def read_registration(task, expected_units, files_host, session, headers):
    from urllib.parse import urlsplit

    def read(name):
        artifact = task.artifacts[name]
        expected = urlsplit(files_host)
        actual = urlsplit(artifact.url)
        if (actual.scheme, actual.netloc) != (expected.scheme, expected.netloc):
            raise ValueError(f"Unexpected artifact host for {name}")
        if not 0 < artifact.size <= 128 * 1024:
            raise ValueError(f"Unexpected metadata size for {name}")
        with session.get(artifact.url, headers=headers, allow_redirects=False,
                         stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            payload = response.raw.read(artifact.size + 1)
        if len(payload) != artifact.size or hashlib.sha256(payload).hexdigest() != artifact.hash:
            raise ValueError(f"Registered metadata differs for {name}")
        return json.loads(payload)

    expected_units = set(expected_units)
    admitted = read("four-card-slot-admission")
    slots = dict(admitted["slots"])
    if (set(slots) != expected_units or len(admitted["slots"]) != len(slots)
            or len(set(slots.values())) != len(slots) or admitted["worker"] != task.data.last_worker):
        raise ValueError("Batch slot admission differs")
    outcomes = read("parallel-replay-registered-results")
    if set(outcomes) != {str(unit) for unit in expected_units}:
        raise ValueError("Registered outcomes differ from the expected unit set")
    result = {}
    for unit, gpu in slots.items():
        outcome = outcomes[str(unit)]
        if outcome["gpu_uuid"] != gpu:
            raise ValueError(f"GPU binding differs for unit {unit}")
        refs = outcome["artifacts"]
        for label, ref in refs.items():
            if ref["name"] != f"unit{unit}-{label.replace('_', '-')}":
                # Replay logs have a distinct name from seal logs.
                if (label, ref["name"]) != ("log", f"unit{unit}-replay-log"):
                    raise ValueError(f"Artifact name differs for unit {unit}")
            artifact = task.artifacts[ref["name"]]
            if (artifact.hash, artifact.size) != (ref["sha256"], ref["bytes"]):
                raise ValueError(f"Artifact identity differs for unit {unit}")
        successful = outcome.get("exit_code") == outcome.get("seal_exit_code") == 0
        result[unit] = dict(outcome, ready_for_archive_readback=(
            successful and "registration_error" not in outcome
            and {"archive", "seal", "log", "seal_log"} <= refs.keys()
            and refs["seal"]["sha256"] == outcome.get("seal_sha256")
        ))
    return result


def collect_unit_archive(task, unit, outcome, output, files_host, session, headers):
    """Verify a registered archive and its replay seal before numeric acceptance."""
    import shutil
    import tarfile
    import time
    from pathlib import Path, PurePosixPath
    from urllib.parse import urlsplit

    if not outcome["ready_for_archive_readback"]:
        raise ValueError(f"Unit {unit} has no sealed replay")
    output = Path(output)
    refs = outcome["artifacts"]
    if shutil.disk_usage(output.parent).free < refs["archive"]["bytes"] + 1024**3:
        raise OSError("Insufficient space to collect the registered archive")
    output.mkdir()

    def collect(label, path):
        ref = refs[label]
        asset = task.artifacts[ref["name"]]
        host = urlsplit(files_host)
        url = urlsplit(asset.url)
        if (url.scheme, url.netloc) != (host.scheme, host.netloc):
            raise ValueError(f"Unexpected artifact host for {label}")
        if (asset.size, asset.hash) != (ref["bytes"], ref["sha256"]):
            raise ValueError(f"Registration changed for {label}")
        digest = hashlib.sha256()
        received = 0
        with session.get(asset.url, headers=headers, allow_redirects=False, stream=True,
                         timeout=(15, 120)) as response, path.open("xb") as stream:
            response.raise_for_status()
            for block in response.iter_content(1024**2):
                received += len(block)
                if received > asset.size:
                    raise ValueError(f"Registered size exceeded for {label}")
                digest.update(block)
                stream.write(block)
        if (received, digest.hexdigest()) != (asset.size, asset.hash):
            raise ValueError(f"Registered bytes differ for {label}")

    seal_path = output / "seal.json"
    archive = output / "archive.tar.gz"
    collect("seal", seal_path)
    seal = json.loads(seal_path.read_bytes())
    collect("archive", archive)
    prefix = f"complete-unit-{unit:04d}"
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        paths = {}
        for member in members:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or not path.parts or path.parts[0] != prefix
                    or ".." in path.parts or path.as_posix() in paths
                    or not (member.isfile() or member.isdir())):
                raise ValueError(f"Invalid archive member {member.name}")
            paths[path.as_posix()] = member
        size = sum(member.size for member in members)
        while shutil.disk_usage(output).free < size + 1024**3:
            print(f"Unit {unit} is waiting for {size + 1024**3} free bytes to unpack", flush=True)
            time.sleep(60)
        for member in members:
            target = output / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, target.open("xb") as destination:
                    shutil.copyfileobj(source, destination, 1024**2)
                if target.stat().st_size != member.size:
                    raise ValueError(f"Archive member length differs for {member.name}")
    replay = output / prefix / "replay"
    for name, pin in seal["files"].items():
        if PurePosixPath(name).name != name:
            raise ValueError(f"Invalid sealed path {name}")
        path = replay / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (path.stat().st_size, digest) != (pin["bytes"], pin["sha256"]):
            raise ValueError(f"Sealed replay bytes differ for {name}")
    return seal
