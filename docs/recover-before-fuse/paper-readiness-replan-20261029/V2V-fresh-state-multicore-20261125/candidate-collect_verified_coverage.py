"""Read completed ClearML six-check joins and update the supplement beside this script.

Run with python3 collect_verified_coverage.py. CLEARML_API_ACCESS_KEY and
CLEARML_API_SECRET_KEY override ~/clearml.conf. Use --inventory for a relocated
copy of the frozen execution-unit inventory.
"""
import argparse
import ast
import base64
import fcntl
import hashlib
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


if not __debug__:
    raise RuntimeError("Coverage collection requires enabled verification assertions")

ROOT = Path(__file__).resolve().parent
CPU4_ROOT = ROOT.parent / 'V2V-fresh-state-multicore-20261125'
sys.path.insert(0, str(CPU4_ROOT))
import cpu4_registry_candidate as CPU4
INVENTORY = Path("/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/"
                 "full81-original-execution-units-20261024/execution-units.json")
INVENTORY_SHA = "028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d"
ANCHOR = "historical-69-coverage-membership-readback.json"
ANCHOR_SHA = "6750b0bebd9ba1ac264cdea4f4dc6ef449a7e989aec146469d3ca37519daac72"
CASE_JOIN_SHA = "c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc"
BATCHES = {
    "a067e8ce5a52455a91b66a9f2a0eee7e": ([14], "206cfdde9963b5f5a6d64fd0cfbc08c83008542b3d9426b50498e949b94e4143"),
    "0cddb094ca5342359b6aa2c8750d250d": ([41], "e5d84761c70b2c76ab8e1fac1154f2fe7b9c24e2416fe973323820d878d121ef"),
    "5026b427e837433f959f821841faacac": ([50, 53, 59, 68], "2cdde05d9b6e5951a3b04d733a9661196d3f61f5ed0cd3c3277f0180da5a0938"),
    "70e3a26a2465467781001a969aa97cfc": ([5, 23, 32, 77], "26bd434c5366f3dc8a75993782e6b7a4fa767760f40aa5be1fef92b5e4bb5902"),
}
KINDS = {"raw", "factors", "structure", "causal", "fresh_state", "conditional_action_search"}
API = "http://10.100.35.118:8008"
FILES = "http://10.100.35.118:8081"
FILES_NETLOCS = {"10.100.34.118:8081", "10.100.35.118:8081"}
MAX_RECEIPT_BYTES = 2_500_000


def digest(body):
    return hashlib.sha256(body).hexdigest()


def encoded(doc):
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ClearML:
    def __init__(self):
        config_path = Path(os.environ.get("CLEARML_CONFIG_FILE", "~/clearml.conf")).expanduser()
        config = config_path.read_text() if config_path.is_file() else ""

        def setting(env, key):
            if os.environ.get(env):
                return os.environ[env]
            match = re.search(
                r"""(?:^|[{,\n])\s*["']?""" + re.escape(key)
                + r"""["']?\s*[:=]\s*(?:"([^"\n]+)"|'([^'\n]+)'|([^\s,}]+))""",
                config,
            )
            return next((s for s in match.groups() if s is not None), "") if match else ""

        api = setting("CLEARML_API_HOST", "api_server") or API
        files = setting("CLEARML_FILES_HOST", "files_server") or FILES
        if api.rstrip("/") != API or files.rstrip("/") != FILES:
            raise ValueError("Unrecognized ClearML API or file server")
        key = setting("CLEARML_API_ACCESS_KEY", "access_key")
        secret = setting("CLEARML_API_SECRET_KEY", "secret_key")
        if not key or not secret:
            raise ValueError("ClearML credentials are required")
        self.opener = build_opener(ProxyHandler({}), NoRedirect())
        self.authorization = "Basic " + base64.b64encode(f"{key}:{secret}".encode()).decode()
        token = self._api("auth.login", {})["token"]
        if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9._~+/=\-]+", token):
            raise ValueError("Invalid ClearML login response")
        self.authorization = "Bearer " + token

    def _api(self, method, payload):
        req = Request(API + "/" + method, data=json.dumps(payload).encode(),
                      headers={"Authorization": self.authorization, "Content-Type": "application/json"})
        # Frozen join scripts embed the original input bundle in the edit request.
        with self.opener.open(req, timeout=180 if method == "tasks.edit" else 30) as response:
            return json.load(response)["data"]

    @lru_cache(maxsize=None)
    def get_task(self, task_id):
        assert re.fullmatch(r"[0-9a-f]{32}", task_id)
        task = self._api("tasks.get_by_id", {"task": task_id})["task"]
        assert task["id"] == task_id
        return task

    def read_artifact(self, metadata):
        src = urlsplit(metadata["uri"])
        if src.scheme != "http" or src.netloc not in FILES_NETLOCS or src.query or src.fragment:
            raise ValueError("Unrecognized registered artifact address")
        size = metadata["content_size"]
        assert 0 < size <= MAX_RECEIPT_BYTES and src.path.startswith("/")
        url = urlunsplit(("http", urlsplit(FILES).netloc, src.path, "", ""))
        req = Request(url, headers={"Authorization": self.authorization, "Accept-Encoding": "identity"})
        with self.opener.open(req, timeout=30) as response:
            return response.read(size + 1)


def metadata_for(task, key):
    record, = [a for a in task["execution"]["artifacts"] if a["key"] == key]
    return record


def pull(task, key, folder, read_artifact, expected=None):
    assert Path(key).name == key and key not in (".", "..")
    artifact = metadata_for(task, key)
    ref = dict(task=task["id"], key=key, bytes=artifact["content_size"], sha256=artifact["hash"])
    if expected is not None:
        assert ref == expected
    body = read_artifact(artifact)
    assert 0 < len(body) == ref["bytes"] <= MAX_RECEIPT_BYTES and digest(body) == ref["sha256"]
    path = folder / (key + ".json")
    with path.open("xb") as output:
        output.write(body)
    return json.loads(body), ref


def validated_case(unit, proof, summary_row, original, receipt):
    assert proof == summary_row and proof["unit"] == receipt["unit"] == unit
    assert proof["case_acceptance_verified"] is True and proof["cases"] == 1
    assert proof["original_case_join_sha256"] == CASE_JOIN_SHA and set(proof["sources"]) == KINDS
    assert proof["case"] == [original[k] for k in ("seed", "sequence_id", "delay_us")]
    assert proof["events"] == receipt["events"] == original["events"]
    assert proof["rows"] == receipt["factor_rows"] == original["expected_original_factor_rows"]
    assert proof["archive"] == receipt["archive"] and proof["producer"] == receipt["producer"]
    assert proof["database_sha256"] == receipt["database"]["sha256"]
    assert receipt["all_event_ids_and_serialized_outputs_verified"] is True


def derived_subset_source(parent, members, selected):
    if not selected or len(selected) >= len(members) or len(set(selected)) != len(selected):
        raise ValueError("A split must contain a nonempty strict subset of its parent")
    if any(type(unit) is not int for unit in selected) or selected != [u for u in members if u in selected]:
        raise ValueError("Unknown or out-of-order subset membership")
    head, marker, tail = parent.partition("\nSPECS=")
    literal, newline, foot = tail.partition("\n")
    if not marker or not newline or marker in foot:
        raise ValueError("Expected one SPECS assignment in the registered parent")
    specs = ast.literal_eval(literal)
    if repr(specs) != literal or [spec["unit"] for spec in specs] != members:
        raise ValueError("The registered parent SPECS is inconsistent")
    return head + marker + repr([spec for spec in specs if spec["unit"] in selected]) + newline + foot


def subset_batches(root, api_get, candidate=None):
    records = {}
    for path in sorted(root.glob("strict-subset-*.json")):
        item = json.loads(path.read_bytes())
        assert path.name == f"strict-subset-{item['task']}.json"
        records[item["task"]] = item
    if candidate is not None:
        new_id = candidate["task"]
        if new_id in records:
            assert records[new_id] == candidate
        records[new_id] = candidate

    batches = dict(BATCHES)
    claimed = set()
    for child, item in records.items():
        parent_id = item["parent"]
        members, original_digest = BATCHES[parent_id]
        assert child not in BATCHES and re.fullmatch(r"[0-9a-f]{32}", child)
        parent = api_get(parent_id)
        assert parent["id"] == parent_id and parent["status"] == "created"
        original = parent["script"]["diff"]
        assert digest(original.encode()) == item["parent_sha256"] == original_digest
        units = item["units"]
        assert not claimed.intersection(units)
        desired = original if units == members else derived_subset_source(original, members, units)
        task = api_get(child)
        assert task["id"] == child and task["project"] == parent["project"]
        if units == members or task["script"]["diff"] != desired:
            desired = stage_frozen_semantic_entry(desired)
        assert task["script"]["diff"] == desired
        child_sha = digest(desired.encode())
        assert item["source_sha256"] == child_sha
        batches.pop(parent_id, None)
        batches[child] = (units, child_sha)
        claimed.update(units)
    return CPU4.overlay(root, api_get, batches, BATCHES, stage_frozen_semantic_entry)


def register_subset(root, record, api_get):
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subset_batches(root, api_get, candidate=record)
        dest = root / f"strict-subset-{record['task']}.json"
        payload = encoded(record)
        with NamedTemporaryFile(dir=root, prefix=".strict-subset-") as staged:
            staged.write(payload)
            staged.flush()
            os.fsync(staged.fileno())
            try:
                os.link(staged.name, dest)
            except FileExistsError:
                assert dest.read_bytes() == payload
        assert dest.read_bytes() == payload
    finally:
        os.close(lock)


def stage_frozen_semantic_entry(program):
    path = INVENTORY.parent.parent / "run_frozen_semantic_check.py"
    body = path.read_bytes()
    pin = "1098ffb148e906b8b26269b51e2622fcb891d2a1eed92fb25cfdf76246fd345f"
    assert digest(body) == pin
    marker = "    route=stage_controls(root);assert sha(route)==FRESH_ROUTE"
    assert program.count(marker) == 1
    stage = [
        "    semantic = authority/'V2V-independent-raw-context-inputs-20261023/run_frozen_semantic_check.py'",
        "    assert not any(p.is_symlink() for p in (semantic,*semantic.parents))",
        "    if not semantic.exists():",
        "        with semantic.open('xb') as f:",
        "            f.write(base64.b64decode(" + repr(base64.b64encode(body).decode()) + ",validate=True))",
        "    assert sha(semantic) == " + repr(pin),
    ]
    return program.replace(marker, "\n".join([*stage, marker]))


def collect(join, inventory, root, api_get, read_artifact, batch=None):
    units, script_sha = BATCHES[join] if batch is None else batch
    task = api_get(join)
    assert task["id"] == join and digest(task["script"]["diff"].encode()) == script_sha
    if task["status"] != "completed":
        return []

    with TemporaryDirectory(dir=root) as temporary:
        folder = Path(temporary) / join
        folder.mkdir()
        summary, summary_ref = pull(task, "strict-join-summary", folder, read_artifact)
        assert summary["failed"] == [] and summary["pending"] == []
        cases = summary["verified_cases"]
        assert sorted(row["unit"] for row in cases) == sorted(units)
        assert len({row["database_sha256"] for row in cases}) == len(units)
        cases_by_id = {row["unit"]: row for row in cases}
        manifest = dict(join_task=join, join_source_sha256=script_sha, summary=summary_ref, units={})
        expected_refs = [summary_ref]
        additions = []
        for unit in units:
            proof, proof_ref = pull(task, f"unit{unit}-strict-six-check-join", folder, read_artifact)
            receipt_task = "ddca99cf430f41809f79b65fcb761f11" if unit == 41 else "67175ab3dbe149a59d77606a8b710e8e"
            receipt, receipt_ref = pull(api_get(receipt_task), f"unit{unit}-independent-archive-readback",
                                        folder, read_artifact)
            assert receipt_ref["task"] == receipt_task and proof["archive_readback_sha256"] == receipt_ref["sha256"]
            validated_case(unit, proof, cases_by_id[unit], inventory[unit], receipt)
            producer = api_get(proof["producer"])
            archive = metadata_for(producer, f"unit{unit}-complete-resume")
            assert producer["id"] == proof["producer"]
            assert proof["archive"] == dict(bytes=archive["content_size"], sha256=archive["hash"])
            for kind, ref in proof["sources"].items():
                report, _ = pull(api_get(ref["task"]), f"unit{unit}-independent-{kind}", folder, read_artifact, ref)
                assert report.get("binding", report)["database_sha256"] == proof["database_sha256"]
            expected_refs.extend([proof_ref, receipt_ref, *proof["sources"].values()])
            manifest["units"][str(unit)] = dict(proof=proof_ref, archive_receipt=receipt_ref)
            additions.append(dict(unit=unit, case=proof["case"], events=proof["events"], factor_rows=proof["rows"],
                                  producer=proof["producer"], archive=proof["archive"], database_sha256=proof["database_sha256"],
                                  join=join, proof=proof_ref, archive_readback=receipt_ref))

        manifest_bytes = encoded(manifest)
        (folder / "registered-join-readback.json").write_bytes(manifest_bytes)
        file_hashes = {ref["key"] + ".json": ref["sha256"] for ref in expected_refs}
        assert len(file_hashes) == len(expected_refs)
        file_hashes["registered-join-readback.json"] = digest(manifest_bytes)
        assert {p.name: digest(p.read_bytes()) for p in folder.iterdir()} == file_hashes
        destination = root / join
        if not destination.exists():
            folder.rename(destination)
        assert {p.name: digest(p.read_bytes()) for p in destination.iterdir()} == file_hashes
        for row in additions:
            row["join_readback_sha256"] = digest(manifest_bytes)
        return additions


def coverage_view(anchor, inventory, rows):
    previous = set(anchor["derived_from_missing_ids"]["qualified_ids"])
    missing = set(anchor["historically_recorded_missing_ids"])
    assert previous.isdisjoint(missing) and previous | missing == set(range(len(inventory)))
    assert len(previous) == anchor["historically_recorded_qualified_units"] == 69 and len(inventory) == 81
    assert anchor["source"]["index_bytes_included"] is False and anchor["frozen_inventory"]["sha256"] == INVENTORY_SHA
    ids = {row["unit"] for row in rows}
    assert ids <= missing and len(ids) == len(rows) == len({row["database_sha256"] for row in rows})
    for row in rows:
        original = inventory[row["unit"]]
        assert row["case"] == [original[k] for k in ("seed", "sequence_id", "delay_us")]
        assert row["events"] == original["events"] and row["factor_rows"] == original["expected_original_factor_rows"]

    def totals(numbers):
        return dict(units=len(numbers), events=sum(inventory[n]["events"] for n in numbers),
                    factor_rows=sum(inventory[n]["expected_original_factor_rows"] for n in numbers))

    assert totals(previous) == anchor["frozen_inventory"]["qualified_totals_derived"]
    return dict(kind="coverage_supplement_to_historically_verified_index",
                historical_membership=dict(path=ANCHOR, sha256=ANCHOR_SHA, index_sha256=anchor["source"]["sha256"]),
                inventory_sha256=INVENTORY_SHA, historical_qualified_totals=totals(previous),
                newly_joined=sorted(rows, key=lambda r: r["unit"]), newly_joined_totals=totals(ids),
                historical_plus_newly_joined_totals=totals(previous | ids), remaining_ids=sorted(missing - ids))


def update(root, inventory_bytes, api_get, read_artifact):
    assert digest(inventory_bytes) == INVENTORY_SHA
    inventory = json.loads(inventory_bytes)["units"]
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        anchor_bytes = (root / ANCHOR).read_bytes()
        assert digest(anchor_bytes) == ANCHOR_SHA
        anchor = json.loads(anchor_bytes)
        rows = []
        target = root / "coverage-since-historical-69.json"
        previous = json.loads(target.read_bytes())["newly_joined"] if target.exists() else []
        previous53 = next((row["join"] for row in previous if row["unit"] == 53), None)
        for join, batch in subset_batches(root, api_get).items():
            alternate = root / "unit53-a100-join.json"
            repaired = root / "unit53-a100-join-with-semantic-entry.json"
            if repaired.exists():
                alternate = repaired
            if join == "f634e9aaa0944f8ea53e15484446bc7b" and alternate.exists():
                route = json.loads(alternate.read_bytes())
                parent = api_get(join)
                assert batch[0] == [53] and route["parent"] == join and digest(parent["script"]["diff"].encode()) == batch[1]
                child = api_get(route["task"])
                old = "assert worker in ('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7') and not sys.flags.optimize"
                source = parent["script"]["diff"]
                assert source.count(old) == 1 and child["parent"] == join and child["project"] == parent["project"]
                expected = source.replace(old, old.replace("ubuntu26-2", "10.100.34.18-A100"))
                if alternate == repaired:
                    expected = stage_frozen_semantic_entry(expected)
                assert child["script"]["diff"] == expected
                assert child["container"]["image"] == parent["container"]["image"] and child["script"]["requirements"] == parent["script"]["requirements"]
                assert digest(child["script"]["diff"].encode()) == route["source_sha256"]
                if child["status"] == "completed" and (previous53 == child["id"] or (previous53 is None and parent["status"] != "completed")):
                    assert child["last_worker"] in ("10.100.34.18-A100:gpu0,1,2,3", "10.100.34.18-A100:gpu4,5,6,7")
                    join, batch = child["id"], ([53], route["source_sha256"])
            rows.extend(collect(join, inventory, root, api_get, read_artifact, batch))

        view = coverage_view(anchor, inventory, rows)
        if target.exists():
            old = json.loads(target.read_bytes())
            assert old == coverage_view(anchor, inventory, old["newly_joined"])
            assert all(row in rows for row in old["newly_joined"])
        if rows:
            payload = encoded(view)
            if not target.exists() or target.read_bytes() != payload:
                with NamedTemporaryFile(dir=root, prefix=".coverage-", delete=False) as temp:
                    tmp = Path(temp.name)
                    try:
                        temp.write(payload)
                        temp.flush()
                        os.fsync(temp.fileno())
                        os.replace(tmp, target)
                    finally:
                        tmp.unlink(missing_ok=True)
            assert target.read_bytes() == payload
        return view
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    args = parser.parse_args()
    client = ClearML()
    view = update(ROOT, args.inventory.read_bytes(), client.get_task, client.read_artifact)
    print(json.dumps({k: view[k] for k in (
        "historical_qualified_totals", "newly_joined_totals", "historical_plus_newly_joined_totals", "remaining_ids"
    )}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except HTTPError as exc:
        sys.exit(f"ClearML returned HTTP {exc.code}.")
    except URLError:
        sys.exit("ClearML connection failed.")
