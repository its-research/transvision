"""Verify one unit's independent receipt and extend a pinned coverage index."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

FIELDS = ("unit_index", "seed", "sequence_id", "delay_us", "events", "factor_rows")
CHECKS = {"raw", "factors", "structure", "causal", "fresh_state", "conditional_action_search"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "inventory", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("prior_sha256")
    parser.add_argument("unit", type=int)
    args = parser.parse_args()

    assert digest(args.prior) == args.prior_sha256
    index = read(args.prior)
    assert digest(args.inventory) == index["original_units_SHA256"]
    units = read(args.inventory)["units"]
    assert len(units) == index["total_units"] == 81
    number = args.unit
    prefix = f"unit{number}"
    directory = args.root / f"{prefix}-independent-registered-readback-once"
    receipt_path = directory / "registered-readback-complete.json"
    receipt = read(receipt_path)
    assert receipt["registered_full_SHA_and_terminal_receipt_links_passed"]
    assert receipt["inventory_links_passed"]
    for stage, key in (("production", "producer_task_id"), ("independent", "task_id")):
        submission = read(args.root / f"{prefix}-{stage}-submission.json")
        assert submission["unit_index"] == number
        assert submission["task_id"] == receipt[key]
    artifacts = receipt["registered_artifacts"]
    for name, ref in artifacts.items():
        assert Path(name).name == name
        path = directory / name
        assert path.stat().st_size == ref["bytes"] and digest(path) == ref["sha256"], name

    proof_name = f"{prefix}-collection--independent-output-prefilter--{prefix}-six-checks-terminal-full-readback.json"
    assert proof_name in artifacts
    proof_path = directory / proof_name
    proof = read(proof_path)
    assert proof["unit_index"] == number
    assert proof[f"complete_{prefix}_six_independent_checks_passed"]
    assert proof["exact_full81_per_case_assertions_passed"]
    assert proof["source_chain_not_rewritten"] and proof["observed_supervisor_exit_code"] == 0
    for kind in ("semantic", "factor"):
        assert proof[f"{kind}_ATOL_RTOL"] == index[f"original_{kind}_ATOL_RTOL"]
    observed = set()
    for ref in proof["complete_SHA_readback"]:
        if "kind" not in ref:
            continue
        relative = ref["path"].split(f"/{prefix}-independent-{receipt['task_id']}/", 1)[1]
        name = f"{prefix}-" + relative.replace("/", "--")
        assert artifacts[name] == {key: ref[key] for key in ("bytes", "sha256")}
        observed.add(ref["kind"])
    assert observed == CHECKS
    row = {key: proof[key] for key in FIELDS}
    row.update(
        proof_path=str(proof_path), proof_sha256=digest(proof_path),
        registered_transport_proof=str(receipt_path),
        registered_transport_proof_SHA256=digest(receipt_path),
    )
    rows = index["rows"]
    ids = [item["unit_index"] for item in rows]
    assert ids == index["qualified_unit_ids"] and len(ids) == len(set(ids))
    assert number not in ids and 0 <= number < len(units)
    for item in rows + [row]:
        unit = units[item["unit_index"]]
        for field in FIELDS[1:]:
            source_field = "expected_original_factor_rows" if field == "factor_rows" else field
            assert item[field] == unit[source_field]
        assert digest(Path(item["proof_path"])) == item["proof_sha256"]
        if "registered_transport_proof" in item:
            assert digest(Path(item["registered_transport_proof"])) == item["registered_transport_proof_SHA256"]
    rows.append(row)
    rows.sort(key=lambda item: item["unit_index"])
    index.update(
        at=datetime.datetime.now().astimezone().isoformat(),
        qualified_unit_ids=[item["unit_index"] for item in rows],
        qualified_units=len(rows),
        remaining_unqualified_units=81 - len(rows),
        events=sum(item["events"] for item in rows),
        factor_rows=sum(item["factor_rows"] for item in rows),
        prior_coverage_SHA256=args.prior_sha256,
    )
    index.update({
        f"{prefix}_registered_artifacts_reverified": len(artifacts),
        f"{prefix}_production_task": receipt["producer_task_id"],
        f"{prefix}_independent_task": receipt["task_id"],
    })
    with args.output.open("x") as output:
        json.dump(index, output, indent=2)
        output.write("\n")
    print(digest(args.output), index["qualified_units"], index["events"], index["factor_rows"])


if __name__ == "__main__":
    main()
