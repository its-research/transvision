"""One terminal readback on a Linux worker; only reads the completed source Task."""
import hashlib
import json
import math
import re
import sys
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

HOSTS = {"10.100.34.118:8081", "10.100.35.118:8081"}


def registration(task, key):
    item = task.artifacts[key]
    return item.url, item.size, item.hash


def read(task, session, http, host, key, expected=None, parse=False):
    url, size, sha = registration(task, key)
    uri = urlsplit(url)
    assert uri.scheme == "http" and uri.netloc in HOSTS and not (uri.query or uri.fragment)
    assert type(size) is int and size >= 0 and re.fullmatch("[0-9a-f]{64}", sha)
    if expected is not None:
        assert (size, sha) == expected, key
    h = hashlib.sha256()
    length = 0
    body = bytearray()
    headers = session.add_auth_headers({"Accept-Encoding": "identity"})
    with http.get(uri._replace(netloc=host).geturl(), headers=headers, stream=True,
                  allow_redirects=False, timeout=(15, 90)) as response:
        assert response.status_code == 200, (key, response.status_code)
        for chunk in response.iter_content(1024 ** 2):
            length += len(chunk)
            assert length <= size, key
            h.update(chunk)
            if parse:
                body.extend(chunk)
    assert (length, h.hexdigest()) == (size, sha), key
    print(json.dumps(dict(readback_key=key, bytes=size, sha256=sha)), flush=True)
    return json.loads(body) if parse else None


SOURCE = "b69312b2a7494c2dad8ef35fd74be037"
PRODUCTION = "ee2b5167a542488e91292b7c68c47b8c"
NATIVE_READBACK = "c35355c6bba948168081b6c00cc35e96"
SEQUENCES = ("0008", "0005", "0004", "0001")
STAGES = ("structure", "causal", "fresh_state", "action",
          "runtime_raw_cache203_context", "targets")
TARGET_FLAGS = (
    "all_initial_live_states_and_archived_prefix_counts_reconstructed",
    "all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed",
    "all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed",
    "all_raw_probe_root_support_and_exclusive_mass_verified",
    "all_18_features_and_signed_targets_independently_recomputed",
    "all_probe_operations_and_charged_steps_reconstructed",
)


def main():
    assert sys.platform == "linux" and __debug__
    session = Session()
    host = urlsplit(session.get_files_server_host()).netloc
    assert host in HOSTS
    task = Task.get_task(task_id=SOURCE)
    producer = Task.get_task(task_id=PRODUCTION)
    native = Task.get_task(task_id=NATIVE_READBACK)
    assert all(str(t.status) == "completed" for t in (task, producer, native))
    assert task.data.last_worker == "10.100.34.18-A100:gpu4,5,6,7"
    with requests.Session() as http:
        http.trust_env = False
        verified = {}

        def take(t, key, parse=True, declared=None):
            reg = registration(t, key)
            value = read(t, session, http, host, key, (reg[1], reg[2]), parse=parse)
            if declared is not None:
                assert (reg[1], reg[2]) == (declared["bytes"], declared["sha256"])
            verified[t.id, key] = (t, reg)
            return value

        summary = take(task, "quartet-result")
        assert summary["task_id"] == task.id and tuple(summary["sequences"]) == SEQUENCES
        assert summary["original_input_preserved"] is True
        source = take(task, "source-admission")
        assert source["task_id"] == task.id and tuple(source["sequences"]) == SEQUENCES
        take(task, "isolation-proof")
        receipt = take(producer, "receipt")
        assert receipt["task_id"] == producer.id
        ranks = [take(native, f"replay-rank{i}") for i in range(4)]
        specs = {r["sequence_id"]: r for rank in receipt["ranks"] for r in rank["sequences"]}
        model = receipt["plan"]["final_refit_model_sha256"]
        expected = {"optimized-steps"} | {
            f"optimized-{sid}-{suffix}" for sid in SEQUENCES
            for suffix in ("report", "usage", "stdout", "stderr")}
        entries = summary["evidence"]
        assert len(entries) == len(expected) and {e["key"] for e in entries} == expected
        records = {e["key"]: take(task, e["key"], e["key"].endswith(("-report", "-usage")), e)
                   for e in entries}
        joined = {}
        for sid in SEQUENCES:
            row = source["stage"]["source_readback"]["sources"][sid]
            matches = [r[sid] for r in ranks if sid in r]
            assert len(matches) == 1 and matches[0] == row["members"] and len(matches[0]) == 7
            spec = specs[sid]
            events, factors = spec["expected_events"], spec["factor_parity"]["expected_rows"]
            assert spec["completed"] is True
            assert (events, factors, model) == (row["events"], row["factors"], row["model"])
            db = matches[0]["sequence-0.sqlite"]["sha256"]
            report = records[f"optimized-{sid}-report"]
            independent = report["independent_report"]
            factor = report["factor_report"]
            usage = records[f"optimized-{sid}-usage"]
            assert report["sequence_id"] == sid and usage["exit_code"] == 0
            assert report["full46_accepted"] is False
            assert report["requires_verified_source_union"] is True
            assert independent["action"]["capacity_undecided_counted_as_optimal"] is False
            assert all(independent["targets"][key] is True for key in TARGET_FLAGS)
            assert db == report["native_database_sha256"] == report["collected_database_sha256"] == independent["database_sha256"]
            assert all(independent[k]["events"] == events for k in STAGES)
            assert all(independent[k]["atol"] == independent[k]["rtol"] == 1e-8 for k in STAGES if k != "causal")
            context = independent["runtime_raw_cache203_context"]
            assert factors == factor["rows"] == context["rows"] and factor["atol"] == factor["rtol"] == 1e-4
            assert model == context["final_model_sha256"]
            joined[sid] = dict(events=events, factors=factors, labels=independent["targets"]["labels"], database_sha256=db)

    for t in (task, producer, native):
        t.reload()
        assert str(t.status) == "completed"
    for (_, key), (t, reg) in verified.items():
        assert registration(t, key) == reg
    print(json.dumps(dict(stage="quartet_source_join_passed", source=task.id,
                          files_verified=len(verified), source_join=joined,
                          full46_accepted=False)), flush=True)


if __name__ == "__main__":
    main()
