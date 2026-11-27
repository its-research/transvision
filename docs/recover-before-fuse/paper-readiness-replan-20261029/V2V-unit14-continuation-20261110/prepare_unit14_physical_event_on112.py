"""Derive and seal the separately versioned single-event recovery diagnostic."""
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile

BASE = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110/single-event-diagnostic-20261112")
OUT = BASE.parent / "physical-accounting-event272-candidate-20261112"
POLICY = "materialized_prefix_records_v1"


def pin(path):
    raw = path.read_bytes()
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def exactly(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def main():
    additions = json.load(sys.stdin)
    OUT.mkdir()
    ready = json.loads((BASE / "single-event-release-readiness.json").read_bytes())
    assert ready["package"]["sha256"] == "f287a442f6ef23a59066e87c87c9efb350adba26f9e9e5a7873937ac55172744"
    assert pin(BASE / "single-event-contract.json") == ready["contract"]
    for name, raw in additions.items():
        assert Path(name).name == name and name.endswith(".py")
        compile(raw, name, "exec")
        (OUT / name).write_text(raw)
    # The new contract is deliberately distinguishable from the original-cap
    # diagnostic and cannot use its authorization.
    contract = json.loads((BASE / "single-event-contract.json").read_bytes())
    contract.update(kind="V2V_unit14_physical_accounting_single_event_v1", accounting_policy=POLICY,
                    preserve_original_budget=False, preserve_original_numeric_ceilings=True)
    (OUT / "single-event-contract.json").write_text(json.dumps(contract, sort_keys=True, separators=(",", ":")) + "\n")
    origin = BASE.parent / "unit14-native-production-root-unsubmitted-candidate.py"
    assert pin(origin) == contract["original_bootstrap"]
    shutil.copyfile(origin, OUT / origin.name)

    common = (BASE / "single_event_common.py").read_text()
    common += """
_original_authorization = verify_authorization

def verify_authorization(grant, contract_sha):
    _original_authorization(grant, contract_sha)
    require(grant.get('accounting_policy') == 'materialized_prefix_records_v1',
            'separate physical-accounting diagnostic scope required')
"""
    (OUT / "single_event_common.py").write_text(common)
    original = (BASE / "run_single_event.py").read_text()
    prefix, rest = original.split("        observer = CapacityObserver(", 1)
    assert "def execute(args, contract, out):" in prefix
    prefix = exactly(
        prefix,
        "tracker = ExclusiveCompletionTracker.open(copy,\n            expected_prediction_sha256=contract['original_database_head']['meta']['state']['prediction_sha256'],\n            expected_database_sha256=contract['original_database']['sha256'])",
        "tracker, previous_digest = migrate_copy(copy, contract)",
    )
    prefix = exactly(prefix, "original_budget_unchanged=True, independent_numeric_accepted=False",
                     "original_numeric_ceilings_unchanged=True, accounting_policy=POLICY, independent_numeric_accepted=False")
    prefix = exactly(prefix, "from capacity_observer import CapacityObserver\n", "")
    body = """
        return run_bound_event(tracker, stream, torch, CacheDelivery, event, copy, contract, out, previous_digest)
    finally:
        if tracker is not None:
            tracker.close()
"""
    main_tail = "\n\ndef main():" + rest.split("\n\ndef main():", 1)[1]
    main_tail = exactly(main_tail, "if result['status'] != 'expected_capacity_exception_observed':",
                        "if result['status'] != 'physical_accounting_event_committed':")
    runner = prefix + body + "\n" + (OUT / "unit14_physical_event_tail.py").read_text() + main_tail
    parsed = ast.parse(runner)
    calls = [node for node in ast.walk(parsed) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert sum(node.func.attr == "step" for node in calls) == 1
    assert not any(node.func.attr == "replay" for node in calls)
    (OUT / "run_single_event.py").write_text(runner)

    # Keep the worker's original admission prefix and native resource checks.
    entry = (BASE / "diagnostic_clearml_entry.py").read_text()
    entry = exactly(entry, "single diagnostic did not produce the expected measured exception; preserve, no retry",
                    "physical-accounting event did not complete; preserve, no retry")
    (OUT / "diagnostic_clearml_entry.py").write_text(entry)
    ready_members = (
        "single_event_common.py", "run_single_event.py", "diagnostic_clearml_entry.py",
        "single-event-contract.json", origin.name, "physical_prefix_accounting_candidate.py",
        "inherited_merge_runtime_candidate.py", "indexed_inherited_prefix_namespace.py",
    )
    members = {name: pin(OUT / name) for name in ready_members}
    archive = OUT / "single-event-candidate.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        for name in ready_members:
            raw = (OUT / name).read_bytes()
            item = tarfile.TarInfo(name)
            item.size = len(raw)
            item.mode = 0o444
            tar.addfile(item, io.BytesIO(raw))
    with tarfile.open(archive) as tar:
        seen = set()
        for member in tar:
            assert member.isfile() and member.name not in seen
            raw = tar.extractfile(member).read()
            assert members[member.name] == dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            seen.add(member.name)
        assert seen == set(members)
    old_loader = (BASE / "single-event-remote-loader.py").read_text()
    loader = old_loader.split('"""Transport-only bootstrap.', 1)[1]
    package, contract_pin = pin(archive), pin(OUT / "single-event-contract.json")
    constants = dict(PACKAGE_BYTES=package["bytes"], PACKAGE_SHA=package["sha256"],
                     CONTRACT_SHA=contract_pin["sha256"], MEMBERS=members)
    (OUT / "single-event-remote-loader.py").write_text(
        "".join(f"{name}={value!r}\n" for name, value in constants.items()) + '"""Transport-only bootstrap.' + loader
    )
    for path in OUT.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    result = dict(
        package=package, contract=contract_pin, members=members, policy=POLICY,
        one_event_ordinal=272, original_worker_admission_preserved=True,
        original_input_copy_full_hash_required=True, original_committed_history_rechecked=True,
        expected_numeric_limits_unchanged=True, original_logical_accounting_used=False,
        static_package_verified=True, publication_started=False, original_event_executed=False,
        scientific_acceptance=False,
    )
    (OUT / "candidate-readiness.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "members"}))


if __name__ == "__main__":
    main()
