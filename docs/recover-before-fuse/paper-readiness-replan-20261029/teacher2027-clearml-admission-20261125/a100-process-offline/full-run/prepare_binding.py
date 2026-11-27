"""Online ClearML preparation for the offline teacher2027 sequence oracle."""
if not __debug__:
    raise RuntimeError("Python assertions are required for this verifier")

import ast
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

TASK = "ee2b5167a542488e91292b7c68c47b8c"
RECIPE = "c0fa98c8f4ddeaf9581cbc5404ad6422335136331999ee0e856b3ec8621e77d9"
PRODUCER_ENTRY = "bb6957677b4818c9931acfdc1d35351d80d997f69fbf8a536707f67a04c2998e"
READBACK = "c35355c6bba948168081b6c00cc35e96"
READBACK_RESULT_SHA = "154983b79393460e28b98e0c79cd4bd3baa28b4a2a0b63e25d052722edefbe97"
HANDOFF_SHA = "1b6ac357ab07098b16441b0e7440e5d1abc0d6426717a2f340a05a518a68b636"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def fetch(task, key, expected_sha, destination):
    import requests
    from clearml.backend_api.session import Session

    assert str(task.status) == "completed"
    artifact = task.artifacts[key]
    url, size = artifact.url, artifact.size
    assert artifact.hash == expected_sha and type(size) is int and 0 < size < 8 * 1024**2
    parsed = urlsplit(url)
    assert parsed.scheme == "http" and parsed.netloc in ("10.100.34.118:8081", "10.100.35.118:8081")
    assert not parsed.query and not parsed.fragment
    headers = Session().add_auth_headers({"Accept-Encoding": "identity"})
    with requests.Session() as transport:
        transport.trust_env = False
        with transport.get(url, headers=headers, stream=True, timeout=(10, 60), allow_redirects=False) as response:
            assert response.status_code == 200
            chunks = bytearray()
            for block in response.iter_content(65536):
                chunks.extend(block)
                assert len(chunks) <= size
    assert len(chunks) == size and digest(chunks) == expected_sha
    task.reload()
    present = task.artifacts[key]
    assert str(task.status) == "completed" and (present.url, present.size, present.hash) == (url, size, expected_sha)
    with destination.open("xb") as stream:
        stream.write(chunks)
    return json.loads(chunks)


def original_admission(source, task_class):
    """Keep the original producer's full teacher_admission function and constants."""
    assert digest(source.encode()) == PRODUCER_ENTRY
    functions = {"teacher_admission"}
    constants = {"PARENT_MAIN_SHA", "WITNESS_BOOTSTRAP_SHA", "WITNESS_ADMISSION"}
    module = ast.parse(source)
    selected = []
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in constants:
                selected.append(node)
    assert len(selected) == len(functions) + len(constants)

    def fetch_prerequisite(spec, destination):
        parent = task_class.get_task(task_id=spec["task"])
        proof = fetch(parent, spec["key"], spec["sha256"], destination)
        assert destination.stat().st_size == spec["bytes"]
        return proof

    namespace = dict(Task=task_class, fetch=fetch_prerequisite, json=json, hashlib=hashlib, canonical=canonical)
    exec(compile(ast.Module(body=selected, type_ignores=[]), "<original_teacher_admission>", "exec"), namespace)
    return namespace["teacher_admission"]


def prepare(root, handoff_raw, summary_raw, registered_raw):
    """Called by the registered online supervisor before making these inputs read-only."""
    from clearml import Task

    assert __debug__ and os.environ["CLEARML_TASK_ID"] not in (TASK, READBACK)
    assert digest(handoff_raw) == HANDOFF_SHA
    handoff = json.loads(handoff_raw)
    pins = handoff["readback_files_sha256"]
    assert handoff["task_id"] == TASK
    assert digest(summary_raw) == pins["summary.json"] and digest(registered_raw) == pins["registered.json"]
    producer = Task.get_task(task_id=TASK)
    readback_task = Task.get_task(task_id=READBACK)
    assert str(producer.status) == str(readback_task.status) == "completed"
    plan = json.loads(producer.get_parameters()["General/plan"])
    assert digest(canonical(plan)) == RECIPE
    registered = json.loads(registered_raw)
    assert handoff["registered"] == registered == {
        key: {"sha256": value.hash, "bytes": value.size, "uri": value.url}
        for key, value in producer.artifacts.items()}
    root.mkdir()
    readback = root / "readback"
    readback.mkdir()
    for dest, raw in ((root / "final-oracle-handoff.json", handoff_raw),
                      (readback / "summary.json", summary_raw), (readback / "registered.json", registered_raw)):
        with dest.open("xb") as stream:
            stream.write(raw)
    for key in ("receipt", "exclusive-source-manifest"):
        fetch(producer, key, pins[key + ".json"], readback / (key + ".json"))
    for rank in range(4):
        key = "replay-rank" + str(rank)
        fetch(readback_task, key, pins[key + ".json"], readback / (key + ".json"))
    native = fetch(readback_task, "native-readback-result",
                   READBACK_RESULT_SHA, root / "native-readback-result.json")
    assert native == {"task": READBACK, "producer": TASK, "files": 322, "bytes": 651453698617,
                      "rank_manifest_matches": {f"replay-rank{i}": True for i in range(4)},
                      "numerical_acceptance": False}
    original_admission(producer.data.script.diff, Task)(plan, root)
    proof = json.loads((root / "final-main-prerequisite.json").read_bytes())
    evidence = {"source_production_task": TASK, "producer_entry_sha256": PRODUCER_ENTRY,
                "main_acceptance_sha256": proof["registered_main_acceptance_SHA256"],
                "main_byte_evidence_sha256": proof["composed_byte_evidence_SHA256"],
                "main_prerequisite_publication": plan["final_main_prerequisite_artifact"],
                "registered_proof_sha256": digest((root / "final-main-prerequisite.json").read_bytes()),
                "main_task_id": proof["main_task_id"], "witness_task_id": "e547e2d97df94f1caf0e26f252689afc",
                "original_teacher_admission_passed": True}
    with (root / "prerequisite.json").open("xb") as stream:
        stream.write(canonical(evidence))
    return digest(canonical(evidence))
