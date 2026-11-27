"""Run the remaining unit 14 schedule on a verified physical-accounting copy."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time


def resume_remaining(tracker, stream, torch, delivery_type, schedule, unit, out, expected_history_sha):
    """Called after the frozen input, model and worker admission checks."""
    if len(schedule) != unit["events"] or unit["events"] != 310:
        raise ValueError("unit 14 schedule scope differs")
    if tracker.meta["events"] != 273:
        raise ValueError("resume requires the independently verified event 000272")
    if old_event_digest(tracker.db, 273) != expected_history_sha:
        raise ValueError("resume history digest differs")
    if tracker.db.execute("SELECT event_id FROM events ORDER BY ordinal").fetchall() != [
        (event["event_id"],) for event in schedule[:273]
    ]:
        raise ValueError("committed schedule prefix differs")

    from physical_prefix_accounting_candidate import ACCOUNTING

    limits = tracker.config
    timings = []
    with torch.inference_mode():
        for ordinal, event in enumerate(schedule[273:], 273):
            started = time.perf_counter()
            result = stream.step(
                [delivery_type(**item) for item in event["deliveries"]],
                **{key: event[key] for key in ("frame_id", "reference_us", "decision_us", "event_id")},
            )
            audit = json.loads(result.tracking_audit_json)
            ledger = audit["prefix_storage_accounting"]
            if (audit["event_id"] != event["event_id"] or ledger["policy"] != ACCOUNTING
                    or ledger["physical_prefix_records"] > limits.max_total_prefix_nodes
                    or audit["total_frontier"] > limits.max_total_frontier
                    or audit["search_steps"] > limits.state.expansion_budget
                    or audit["action_search_steps"] > limits.state.paper_action_budget):
                raise ValueError("committed event failed schedule or numeric ceiling check")
            elapsed = time.perf_counter() - started
            timings.append(dict(ordinal=ordinal, event_id=event["event_id"], seconds=elapsed,
                                physical_prefix_records=ledger["physical_prefix_records"],
                                logical_prefix_records=ledger["logical_prefix_records"]))
            with (out / "resumed-events.jsonl").open("a") as progress:
                progress.write(json.dumps(timings[-1]) + "\n")
    if old_event_digest(tracker.db, 273) != expected_history_sha:
        raise ValueError("resume changed previously committed event bytes")
    if tracker.n != unit["expected_original_factor_rows"]:
        raise ValueError("final factor row count differs")
    if tracker.db.execute("SELECT event_id FROM events ORDER BY ordinal").fetchall() != [
        (event["event_id"],) for event in schedule
    ]:
        raise ValueError("full event coverage differs")
    for name, index in (("predictions.jsonl", 0), ("audit.jsonl", 1)):
        with (out / name).open("xb") as output:
            for row in tracker.db.execute("SELECT prediction,audit FROM events ORDER BY ordinal"):
                output.write(row[index] + b"\n")
    return dict(events=310, resumed_events=len(timings), factor_rows=tracker.n,
                storage_accounting=ACCOUNTING, previous_events_exactly_preserved=273,
                previous_event_bytes_sha256=expected_history_sha,
                output_head=tracker.meta["prediction_sha256"], audit_head=tracker.meta["audit_sha256"],
                factor_rows_sha256=tracker.factor_digest(),
                complete_independent_acceptance_pending=True)
