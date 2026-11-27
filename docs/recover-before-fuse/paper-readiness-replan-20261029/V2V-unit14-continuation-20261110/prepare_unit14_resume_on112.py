"""Seal a 37-event resume package after independent event-272 readback."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tarfile

ROOT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110")
BASE = ROOT / "physical-accounting-event272-candidate-20261112"
READBACK = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112/physical-event272-registered-readback")
OUT = ROOT / "physical-accounting-resume273-20261113"
TASK = "f4b6209084384641bfa29216a8c63b2e"


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def pin(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest)


def main():
    helper = sys.stdin.read()
    compile(helper, "resume_remaining", "exec")
    collection = json.loads((READBACK / "collection.json").read_bytes())
    proof = json.loads((READBACK / "independent-readback.json").read_bytes())
    assert collection["task_id"] == TASK and collection["independent_readback_passed"]
    assert proof["immutable_previous_events"] == 272 and proof["new_factor_support_rows"] == 128
    terminal = json.loads((READBACK / "unpacked/output/terminal.json").read_bytes())
    assert terminal["post_transaction_head"]["last_event_id"] == proof["event_id"]
    assert terminal["post_transaction_head"]["meta"]["state"]["prediction_sha256"] == proof["prediction_sha256"]
    assert terminal["post_transaction_head"]["meta"]["state"]["audit_sha256"] == proof["audit_sha256"]
    db_path = READBACK / "unpacked/output/diagnostic-copy.sqlite"
    assert pin(db_path) == terminal["diagnostic_copy"]
    sys.path.insert(0, str(BASE))
    from run_single_event import old_event_digest
    db = sqlite3.connect(db_path.as_uri()+"?mode=ro&immutable=1", uri=True)
    try:
        history_sha = old_event_digest(db, 273)
    finally:
        db.close()

    OUT.mkdir()
    ready = json.loads((BASE / "candidate-readiness.json").read_bytes())
    for name, expected in ready["members"].items():
        assert pin(BASE / name) == expected
    contract = json.loads((BASE / "single-event-contract.json").read_bytes())
    contract.update(
        kind="V2V_unit14_physical_accounting_resume_v1", maximum_event_calls=37,
        resume_from_ordinal=273, verified_history_sha256=history_sha,
        original_database=terminal["diagnostic_copy"], original_database_head=terminal["post_transaction_head"],
        source_task=TASK, failed_archive=dict(
            bytes=collection["archive_bytes"], sha256=collection["archive_sha256"],
            artifact="single-transaction-diagnostic", member="output/diagnostic-copy.sqlite", task=TASK,
        ),
        event272_readback=pin(READBACK / "independent-readback.json"),
    )
    (OUT / "single-event-contract.json").write_text(json.dumps(contract, sort_keys=True, separators=(",", ":"))+"\n")
    for name in ("physical_prefix_accounting_candidate.py", "inherited_merge_runtime_candidate.py",
                 "indexed_inherited_prefix_namespace.py", "unit14-native-production-root-unsubmitted-candidate.py"):
        (OUT / name).write_bytes((BASE / name).read_bytes())
    common = (BASE / "single_event_common.py").read_text().replace("grant.get('maximum_event_calls') == 1", "grant.get('maximum_event_calls') == 37")
    (OUT / "single_event_common.py").write_text(common)
    runner = (BASE / "run_single_event.py").read_text()
    runner = replace(runner, "tracker, previous_digest = migrate_copy(copy, contract)", """from physical_prefix_accounting_candidate import PhysicalPrefixAccountingTracker
        tracker = PhysicalPrefixAccountingTracker.open(
            copy, expected_prediction_sha256=contract['original_database_head']['meta']['state']['prediction_sha256'],
            expected_database_sha256=contract['original_database']['sha256'],
        )""")
    runner = replace(runner, "is None,\n                'diagnostic event already committed'", "is not None,\n                'independently verified event missing'")
    runner = replace(runner, "return run_bound_event(tracker, stream, torch, CacheDelivery, event, copy, contract, out, previous_digest)", """schedule = [events[i] for i in unit['event_indices']]
        result = resume_remaining(tracker, stream, torch, CacheDelivery, schedule, unit, out, contract['verified_history_sha256'])
        result.update(status='physical_accounting_resume_completed', resume_database_path=copy.name)
        return result""")
    runner = runner.replace("contract['maximum_event_calls'] == 1", "contract['maximum_event_calls'] == 37")
    runner = runner.replace("'physical_accounting_event_committed'", "'physical_accounting_resume_completed'")
    # Drop the unused single-event migration and execution helpers. Keep the
    # shared historical digest and frozen input/worker checks.
    start = runner.index("\ndef migrate_copy(")
    end = runner.index("\ndef main():", start)
    runner = runner[:start] + "\n" + helper + "\n" + runner[end:]
    calls = [node for node in ast.walk(ast.parse(runner)) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "step"]
    assert len(calls) == 1
    (OUT / "run_single_event.py").write_text(runner)
    entry = (BASE / "diagnostic_clearml_entry.py").read_text()
    entry = replace(entry, "str(source.status) == 'failed'", "str(source.status) == 'completed'")
    entry = replace(entry, "source.artifacts['failed-partial-unit']", "source.artifacts[contract['failed_archive']['artifact']]")
    entry = replace(entry, "'single_event_only': True", "'resume_event_count': 37")
    (OUT / "diagnostic_clearml_entry.py").write_text(entry)
    members = {path.name: pin(path) for path in sorted(OUT.iterdir())}
    archive = OUT / "single-event-candidate.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        for name in members:
            payload = (OUT / name).read_bytes()
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == sorted(members)
        for member in tar:
            raw = tar.extractfile(member).read()
            assert members[member.name] == dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    loader = (BASE / "single-event-remote-loader.py").read_text().split('"""Transport-only bootstrap.', 1)[1]
    loader = loader.replace("grant.get('maximum_event_calls')==1", "grant.get('maximum_event_calls')==37")
    contract_pin, package = pin(OUT / "single-event-contract.json"), pin(archive)
    constants = dict(PACKAGE_BYTES=package["bytes"], PACKAGE_SHA=package["sha256"], CONTRACT_SHA=contract_pin["sha256"], MEMBERS=members)
    (OUT / "single-event-remote-loader.py").write_text(
        "".join(f"{name}={value!r}\n" for name, value in constants.items()) + '"""Transport-only bootstrap.' + loader
    )
    for path in OUT.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    result = dict(package=package, contract=contract_pin, members=members, resume_from=273, expected_events=310,
                  expected_factors=39484, verified_history_sha256=history_sha, accounting_policy=contract["accounting_policy"])
    (OUT / "candidate-readiness.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: v for k,v in result.items() if k != "members"}))


if __name__ == "__main__":
    main()
