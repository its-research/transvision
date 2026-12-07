"""Stage a source-bound quartet on an admitted node from existing ClearML artifacts."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import urlsplit


def registration(task, key):
    task.reload()
    if str(task.status) != "completed":
        raise ValueError("archive source is not completed")
    artifact = task.artifacts[key]
    return {"key": key, "uri": artifact.url, "bytes": artifact.size, "sha256": artifact.hash}


def normalized_members(files):
    return {name: {"bytes": record["bytes"], "sha256": record["sha256"]}
            for name, record in files.items()}


def load_members(directory, plan):
    handoff = (directory / "final-oracle-handoff.json").read_bytes()
    if hashlib.sha256(handoff).hexdigest() != plan["source_handoff_sha256"]:
        raise ValueError("final source handoff SHA mismatch")
    handoff = json.loads(handoff)
    if handoff["task_id"] != plan["source_task"]:
        raise ValueError("handoff source task mismatch")
    expected = set(plan["order"])
    rows = {}
    for rank in range(4):
        name = f"replay-rank{rank}.json"
        raw = (directory / "readback" / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != handoff["readback_files_sha256"][name]:
            raise ValueError("final rank file manifest SHA mismatch")
        files = json.loads(raw)
        for sid in expected & files.keys():
            if sid in rows or len(files[sid]) != 7:
                raise ValueError("final coverage must identify seven original files exactly once")
            rows[sid] = (rank, normalized_members(files[sid]))
    if rows.keys() != expected:
        raise ValueError("missing sequence source identity in final manifests")
    if sum(item["bytes"] for _, files in rows.values() for item in files.values()) != plan["original_member_bytes"]:
        raise ValueError("first batch source total changed")
    return rows


def response(transport, host, headers, reg):
    uri = urlsplit(reg["uri"])
    if (uri.scheme != "http" or uri.netloc not in {"10.100.34.118:8081", "10.100.35.118:8081"}
            or uri.query or uri.fragment or not uri.path.startswith("/")):
        raise ValueError("invalid existing file server URI")
    return transport.get(uri._replace(netloc=host).geturl(), headers=headers, stream=True,
                         allow_redirects=False, timeout=(10, 90))


def stream_sources(plan, binding_dir, root, *, stage_archive, write_new):
    """Run only after live CPU, disk and existing-source transfer admission.

    Uses two concurrent bounded streams to avoid retaining compressed archives or
    doing network I/O in the frozen numerical child. Never retries or removes input.
    """
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests

    if len(plan["order"]) != 4 or set(plan["order"]) != set(plan["archives"]):
        raise ValueError("first quartet registration is incomplete")
    expected = load_members(binding_dir, plan)
    if root.parent.resolve(strict=True) != root.parent or shutil.disk_usage(root.parent).free < plan["additional_disk_bytes"]:
        raise ValueError("native output directory or free capacity rejected")
    seal = Task.get_task(task_id=plan["seal_task"])
    registered = {}
    for sid in plan["order"]:
        archive = registration(seal, "sequence-" + sid)
        proof = registration(seal, "proof-" + sid)
        pins = plan["archives"][sid]
        if ((archive["sha256"], archive["bytes"], proof["sha256"]) !=
                (pins["sha256"], pins["bytes"], pins["proof_sha256"]) or not 0 < proof["bytes"] <= 64 * 1024):
            raise ValueError("sealed archive/proof registration changed")
        registered[sid] = (archive, proof)

    host = urlsplit(Session.get_files_server_host())
    if host.scheme != "http" or host.netloc not in {"10.100.34.118:8081", "10.100.35.118:8081"}:
        raise ValueError("unexpected configured file server")
    headers = Session().add_auth_headers({"Accept-Encoding": "identity"})
    root.mkdir(mode=0o700)
    production = root / ("rbf-teacher2027-production-" + plan["source_task"])
    production.mkdir()
    for i in range(4):
        (production / f"rank-{i}").mkdir()

    def receive(sid):
        from pair_platform import emit
        rank, files = expected[sid]
        archive, proof = registered[sid]
        with requests.Session() as transport:
            transport.trust_env = False
            with response(transport, host.netloc, headers, proof) as inp:
                if inp.status_code != 200:
                    raise ValueError(f"{sid} seal proof request failed: {inp.status_code}")
                raw = inp.raw.read(proof["bytes"] + 1, decode_content=False)
            if (len(raw), hashlib.sha256(raw).hexdigest()) != (proof["bytes"], proof["sha256"]):
                raise ValueError(f"{sid} seal proof SHA or EOF mismatch")
            row = json.loads(raw)
            if (row["sequence_id"] != sid or row["original_rank"] != rank or row["source_stable"] is not True
                    or row["all_members_verified"] is not True or normalized_members(row["files"]) != files
                    or (row["archive_bytes"], row["archive_sha256"]) != (archive["bytes"], archive["sha256"])):
                raise ValueError(f"{sid} early seal disagrees with the final rank source")
            (root / f"{sid}-proof.json").write_bytes(raw)
            staged = root / ("readback-" + sid)
            emit("native_archive_stream_started", sequence_id=sid, archive_bytes=archive["bytes"])
            with response(transport, host.netloc, headers, archive) as inp:
                if inp.status_code != 200:
                    raise ValueError(f"{sid} archive request failed: {inp.status_code}")
                result = stage_archive(inp.raw, staged, registered=archive, members=files)
        final = production / f"rank-{rank}" / sid
        final.mkdir()
        for name in files:
            (staged / name).rename(final / name)
        emit("native_archive_stream_verified", sequence_id=sid, archive_bytes=result["archive_bytes"], members=len(files))
        return sid, result

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="teacher-source") as pool:
        futures = [pool.submit(receive, sid) for sid in plan["order"][:2]]
        first = [future.result() for future in futures]
        futures = [pool.submit(receive, sid) for sid in plan["order"][2:]]
        sources = dict(first + [future.result() for future in futures])
    for sid, (archive, proof) in registered.items():
        if registration(seal, archive["key"]) != archive or registration(seal, proof["key"]) != proof:
            raise ValueError(f"{sid} registration changed between start and EOF")
    write_new(root / "source-ready.json", {"source_task": plan["source_task"], "seal_task": seal.id,
              "production": str(production), "sources": sources,
              "scientific_acceptance_started": False, "automatic_retry": False})
    return production
