"""Byte-compare frozen and inherited trackers across merges, reload and rollback."""
from pathlib import Path
import hashlib
import json
import sys
import types

ROOT = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
RUNTIME = ROOT / "event272-structural-bound-v2/runtime"
for name in ("transvision", "transvision.models", "transvision.models.event_track_v2x"):
    package = types.ModuleType(name)
    package.__path__ = [str(RUNTIME.joinpath(*name.split(".")))]
    sys.modules[name] = package

import numpy as np
from transvision.models.event_track_v2x.exclusive_completion_tracking import ExclusiveCompletionTracker, PersistentExclusiveCompletionConfig
from transvision.models.event_track_v2x.forest_tracking import ForestTrackingConfig, RawIdentityDetection
from transvision.models.event_track_v2x.identity_forest import IdentityNode
from inherited_merge_runtime_candidate import InheritedMergeExclusiveTracker


def observation(name, when, source, index):
    features = np.zeros(203)
    features[138], features[200], features[201] = 1, .8, .8
    return RawIdentityDetection(
        "0003", IdentityNode(name, source, when-10, when, name), index, when-10,
        [0., 0., 1., 4., 2., 1.5, 0., 0., 0.], np.eye(9)*.2, .8, features, "a"*64,
    )


def step(tracker, event, timestamp, observations=(), rows=()):
    return tracker.step(observations, rows, frame_id=event, event_id=event,
                        reference_us=timestamp, decision_us=timestamp)


def run(tracker_type, path, capacity):
    config = PersistentExclusiveCompletionConfig(
        state=ForestTrackingConfig(active_limit=2, expansion_budget=4, max_model_regret=.05),
        max_total_prefix_nodes=capacity,
    )
    tracker = tracker_type(path, sequence_id="0003", config=config)
    results = []
    try:
        first = tuple(observation(name, 1100000, i % 2, i) for i, name in enumerate(("a", "b", "c")))
        commit = step(tracker, "first", 1100000, first, (((-1, 0.),), ((-1, -6.), (0, 0.)), ((-1, 0.),)))
        results.append((commit.prediction_json, commit.audit_json))
        before = tuple(tracker.db.iterdump())
        try:
            merge = step(tracker, "bridge", 1200000, (observation("bridge", 1200000, 1, 0),),
                         (((-1, -2.), (1, 0.), (2, 1.)),))
        except ValueError as error:
            assert "capacity exhausted" in str(error)
            assert tuple(tracker.db.iterdump()) == before
            return results, None, True
        results.append((merge.prediction_json, merge.audit_json))
        assert any(row["merge_restart"] for row in merge.audit["components"])
        descriptors = None
        if tracker_type is InheritedMergeExclusiveTracker:
            descriptors = tracker.db.execute("SELECT component,source,handles FROM inherited_prefix_descriptor").fetchall()
            assert len(descriptors) == 1 and len(json.loads(descriptors[0][2])) >= 3
        head = tracker.meta["prediction_sha256"]
    finally:
        tracker.close()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    tracker = tracker_type.open(path, expected_prediction_sha256=head, expected_database_sha256=digest)
    try:
        after = step(tracker, "after-reopen", 1300000)
        results.append((after.prediction_json, after.audit_json))
    finally:
        tracker.close()
    return results, descriptors, False


def main():
    directory = ROOT / "inherited-tracker-integration-prototype-v2"
    directory.mkdir()
    original, _, _ = run(ExclusiveCompletionTracker, directory / "explicit.sqlite", 1000)
    inherited, descriptors, _ = run(InheritedMergeExclusiveTracker, directory / "inherited.sqlite", 1000)
    assert original == inherited
    # The original ledger remains binding. Lower the fixture cap below
    # preallocation on the merge and check identical rollback in both variants.
    first_prefixes = json.loads(original[0][1])["total_prefix_nodes"]
    original_low, _, explicit_rollback = run(ExclusiveCompletionTracker, directory / "explicit-tight.sqlite", first_prefixes)
    inherited_low, _, inherited_rollback = run(InheritedMergeExclusiveTracker, directory / "inherited-tight.sqlite", first_prefixes)
    assert original_low == inherited_low and explicit_rollback and inherited_rollback
    result = dict(
        fixture_prediction_and_audit_pairs_byte_equal=len(original),
        inherited_descriptor_count=len(descriptors), inherited_alias_rows=len(json.loads(descriptors[0][2])),
        committed_merge_and_reopened_next_event=True,
        original_logical_cap_enforced_identically=True,
        tight_cap_both_transactions_rolled_back=True,
        model_or_original_unit_event_executed=False,
        production_implementation_changed=False,
    )
    with (directory / "integration-proof.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
