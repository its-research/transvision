"""Check the separately versioned accounting policy against the frozen tracker."""
from verify_unit14_inherited_tracker_integration_on112 import (
    ROOT, ExclusiveCompletionTracker, PersistentExclusiveCompletionConfig,
    ForestTrackingConfig, observation, step,
)
from physical_prefix_accounting_candidate import PhysicalPrefixAccountingTracker, ACCOUNTING
import hashlib
import json


def commits(tracker):
    first = tuple(observation(name, 1100000, i % 2, i) for i, name in enumerate(("a", "b", "c")))
    result = step(tracker, "first", 1100000, first, (((-1, 0.),), ((-1, -6.), (0, 0.)), ((-1, 0.),)))
    before_merge = tuple(tracker.db.iterdump())
    try:
        merged = step(tracker, "bridge", 1200000, (observation("bridge", 1200000, 1, 0),),
                      (((-1, -2.), (1, 0.), (2, 1.)),))
    except ValueError as error:
        assert "capacity exhausted" in str(error)
        assert tuple(tracker.db.iterdump()) == before_merge
        return result, None
    return result, merged


def pair(tracker_type, path, cap):
    config = PersistentExclusiveCompletionConfig(
        state=ForestTrackingConfig(active_limit=2, expansion_budget=4, max_model_regret=.05),
        max_total_prefix_nodes=cap,
    )
    tracker = tracker_type(path, sequence_id="0003", config=config)
    try:
        first, merge = commits(tracker)
        return first, merge, tracker.meta["prediction_sha256"]
    finally:
        tracker.close()


def normalize(audit):
    return {k: v for k, v in audit.items() if k not in (
        "configuration_sha256", "previous_audit_sha256", "total_prefix_nodes", "prefix_storage_accounting",
    )}


def main():
    directory = ROOT / "physical-prefix-accounting-fixture-v2"
    directory.mkdir()
    original_first, original_merge, _ = pair(ExclusiveCompletionTracker, directory / "original-reference.sqlite", 1000)
    tight_first, tight_merge, _ = pair(ExclusiveCompletionTracker, directory / "original-cap10.sqlite", 10)
    path = directory / "physical-cap10.sqlite"
    first, merge, head = pair(PhysicalPrefixAccountingTracker, path, 10)
    assert tight_merge is None
    assert first.prediction_json == tight_first.prediction_json == original_first.prediction_json
    assert merge.prediction_json == original_merge.prediction_json
    _, high_merge, _ = pair(PhysicalPrefixAccountingTracker, directory / "physical-cap1000.sqlite", 1000)
    assert high_merge.prediction_json == original_merge.prediction_json
    assert normalize(high_merge.audit) == normalize(original_merge.audit)
    differences = {key for key, value in normalize(merge.audit).items()
                   if value != normalize(original_merge.audit)[key]}
    assert differences == {"frontier_completion_candidates"}
    assert (original_merge.audit["frontier_completion_candidates"], merge.audit["frontier_completion_candidates"]) == (1, 0)
    assert merge.audit["allocation_trace"] == original_merge.audit["allocation_trace"]
    ledger = merge.audit["prefix_storage_accounting"]
    assert ledger["policy"] == ACCOUNTING and ledger["original_numeric_prefix_ceiling"] == 10
    assert ledger["physical_prefix_records"] == 10 and ledger["logical_prefix_records"] == 13
    assert ledger["inherited_prefix_references"] == 3 and ledger["descriptor_payload_bytes"] > 0
    assert original_merge.audit["search_steps"] == merge.audit["search_steps"] == 4
    db_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    tracker = PhysicalPrefixAccountingTracker.open(path, expected_prediction_sha256=head, expected_database_sha256=db_digest)
    try:
        assert tracker._storage_ledger() == ledger
    finally:
        tracker.close()
    _, denied, _ = pair(PhysicalPrefixAccountingTracker, directory / "physical-cap7.sqlite", 7)
    assert denied is None
    result = dict(
        fixture_merge_original_logical_cap10_rolled_back=True,
        fixture_merge_physical_cap10_committed=True,
        fixture_merge_physical_cap7_rolled_back=True,
        merge_prediction_byte_identical_to_unconstrained_original=True,
        same_ceiling_unconstrained_normalized_audit_identical=True,
        cap10_actual_allocation_trace_identical_to_unconstrained=True,
        cap10_remaining_frontier_completion_candidates_original_and_physical=[1, 0],
        audit_normalization_fields=["configuration_sha256","previous_audit_sha256",
                                    "total_prefix_nodes","prefix_storage_accounting"],
        unchanged_search_steps=merge.audit["search_steps"],
        reopen_ledger_identical=True, fixture_ledger=ledger,
        original_unit14_event_executed=False, production_eligible=False,
    )
    with (directory / "physical-accounting-proof.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
