"""Bound mandatory pre-search prefix rows using frozen prediction-only support."""
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tarfile
import types

FAILURE = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
PRODUCTION = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110")
CONTRACT = PRODUCTION / "single-event-diagnostic-20261112/single-event-contract.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stage_runtime(work, plan, contract):
    archive = FAILURE / "frozen-runtime-archive.tar.gz"
    item = next(item for item in plan["items"] if item["name"] == "runtime")
    assert archive.stat().st_size == item["bytes"] and sha(archive) == item["sha256"]
    runtime = work / "runtime"
    runtime.mkdir()
    with tarfile.open(archive) as source:
        seen = set()
        for member in source:
            target = runtime / member.name
            assert target.resolve().is_relative_to(runtime) and member.name not in seen
            assert member.isfile() or member.isdir()
            seen.add(member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as stream, target.open("xb") as output:
                    shutil.copyfileobj(stream, output)
    overlay = plan["continuation_files"]["persistent_forest_output_prefilter_candidate.py"]
    name = "transvision/models/event_track_v2x/persistent_forest.py"
    data = overlay["text"].encode()
    assert hashlib.sha256(data).hexdigest() == overlay["sha256"] == contract["runtime_sources"][name]["sha256"]
    (runtime / name).write_bytes(data)
    for path, pin in contract["runtime_sources"].items():
        file = runtime / path
        assert file.stat().st_size == pin["bytes"] and sha(file) == pin["sha256"], path
    return runtime


def groups_for(contexts, owners, old_count):
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for context in contexts:
        new = ("new", context.indices[-1])
        root(new)
        for index in context.indices[:-1]:
            previous = ("old", owners[index]) if index < old_count else ("new", index)
            a, b = root(new), root(previous)
            parents[max(a, b)] = min(a, b)
    groups = {}
    for key in tuple(parents):
        groups.setdefault(root(key), []).append(key)
    return [
        (sorted(index for kind, index in group if kind == "old"),
         sorted(index for kind, index in group if kind == "new"))
        for group in groups.values()
    ]


def main():
    assert sha(CONTRACT) == "0aa250affdebdb97e56a055e468cb5ba47b9a2560b0341ef9df11c9fa55ad4fb"
    contract = read(CONTRACT)
    db_path = FAILURE / "committed.sqlite"
    assert sha(db_path) == contract["original_database"]["sha256"]
    producer = PRODUCTION / "unit14-native-production-root-unsubmitted-candidate.py"
    assert sha(producer) == contract["original_bootstrap"]["sha256"]
    tree = ast.parse(producer.read_bytes())
    plan = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(key, ast.Name) and key.id == "PLAN" for key in node.targets))
    work = FAILURE / "event272-structural-bound-v2"
    work.mkdir()
    runtime = stage_runtime(work, plan, contract)
    sys.path.insert(0, str(runtime))
    # Load the frozen submodules directly. Package initializers also import
    # preregistration and training modules unrelated to raw candidate support.
    for name in ("transvision", "transvision.models", "transvision.models.event_track_v2x"):
        package = types.ModuleType(name)
        package.__path__ = [str(runtime.joinpath(*name.split(".")))]
        sys.modules[name] = package
    for name in ("numpy", "scipy"):
        assert importlib.metadata.version(name) == plan["dependency_pins"][name]
    from transvision.models.event_track_v2x.forest_cache_stream import CacheDelivery
    from transvision.models.event_track_v2x.forest_row_context import build_row_contexts
    from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig, cache_detections
    from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
    from transvision.models.event_track_v2x.persistent_forest import _raw

    unit = contract["unit"]
    case = contract["original_case"]
    inputs = CONTRACT.parent / "verified-inputs"
    config = read(inputs / case["configuration"])
    assert sha(inputs / case["configuration"]) == unit["configuration_sha256"]
    policy = PaperForestTrackingConfig(**config["state"])
    cache = NativePaperCache(inputs / "cache", unit["cache_manifest_sha256"])
    origin_us = min(json.loads(metadata)["box_reference_timestamp_us"]
                    for key, (_, metadata) in cache.index.items() if key[0] == unit["sequence_id"])
    db = sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        old_count = db.execute("SELECT count(*) FROM observations").fetchone()[0]

        def build(new, count, decision_us):
            def earlier(lo, hi):
                for i, raw in db.execute(
                    "SELECT i,raw FROM observations WHERE i<? AND state_us BETWEEN ? AND ? ORDER BY i",
                    (count, lo, hi),
                ):
                    yield i, _raw(raw)
            return build_row_contexts(new, old_count=count, older_candidates=earlier, config=policy,
                                      decision_us=decision_us, sequence_id=unit["sequence_id"])

        previous = json.loads(db.execute("SELECT audit FROM events WHERE ordinal=271").fetchone()[0])
        control_count = old_count - previous["new_observations"]
        previous_nodes = [_raw(raw) for (raw,) in db.execute(
            "SELECT raw FROM observations WHERE i>=? ORDER BY i", (control_count,)
        )]
        control = build(previous_nodes, control_count, contract["previous_event"]["decision_us"])
        assert [list(context.indices) for context in control] == previous["cache_ingestion"]["scorer_context_indices"]
        event = contract["event"]
        new = []
        staged = {}
        for delivery in sorted((CacheDelivery(**row) for row in event["deliveries"]),
                               key=lambda item: (item.arrival_us, item.side, item.frame_id)):
            _, metadata = cache.describe(delivery)
            assert delivery.sequence_id == unit["sequence_id"]
            assert max(metadata["box_reference_timestamp_us"], metadata["source_image_timestamp_us"]) <= delivery.arrival_us <= event["decision_us"]
            key = delivery.side, delivery.frame_id
            prior = staged.get(key) or db.execute(
                "SELECT arrival_us,frame_sha FROM cache_receipts WHERE side=? AND frame=?", key
            ).fetchone()
            if prior is not None:
                assert prior[0] <= delivery.arrival_us and prior[1] == delivery.frame_sha256
                continue
            assert delivery.arrival_us >= contract["previous_event"]["decision_us"]
            staged[key] = delivery.arrival_us, delivery.frame_sha256
            new.extend(cache_detections(
                cache.load_arrived(delivery, event["decision_us"]), arrival_us=delivery.arrival_us,
                decision_us=event["decision_us"], origin_us=origin_us, minimum_raw_score=.05,
                maximum_detections=64, candidate_protocol=policy.candidate_protocol,
            ))
        assert len(new) <= config["limits"]["max_new_observations"]
        contexts = build(new, old_count, event["decision_us"])
        owners = dict(db.execute("SELECT global_i,component FROM component_owners"))
        member_count = dict(db.execute("SELECT component,count(*) FROM component_members GROUP BY component"))
        plans = []
        for previous_components, added in groups_for(contexts, owners, old_count):
            if len(previous_components) == 1:
                mandatory = len(added)
            else:
                mandatory = 1 + len(added) + sum(member_count[component] for component in previous_components)
            plans.append(dict(predecessors=previous_components, new_observations=len(added), minimum_new_prefixes=mandatory))
    finally:
        db.close()
    floor = previous["total_prefix_nodes"] + sum(row["minimum_new_prefixes"] for row in plans)
    limit = config["limits"]["max_total_prefix_nodes"]
    assert previous["total_prefix_nodes"] == 968753 and limit == 1000000
    report = dict(
        event_id=event["event_id"], frozen_source_files=len(contract["runtime_sources"]),
        previous_event_context_rows_exactly_matched=len(control), new_context_rows=len(contexts),
        support_indices=[list(context.indices) for context in contexts], affected_groups=plans,
        committed_prefix_rows=previous["total_prefix_nodes"], minimum_preallocation_prefix_rows=floor,
        original_prefix_limit=limit, minimum_excess=max(0, floor-limit),
        bound_scope="Preserved committed snapshot and original component namespace and fallback chain rules",
        model_called=False, failed_event_replayed=False, original_database_modified=False,
    )
    with (work / "bound.json").open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ("support_indices", "affected_groups")}))


if __name__ == "__main__":
    main()
