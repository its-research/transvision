"""Helpers and execution tail for the separately scoped physical-budget diagnostic."""
import hashlib
import sqlite3

POLICY = "materialized_prefix_records_v1"
ORIGINAL_SCHEMA = "persistent_exclusive_completion_component_identity_v1"


def old_event_digest(db, count):
    digest = hashlib.sha256()
    rows = db.execute(
        "SELECT ordinal,event_id,request,prediction,audit FROM events WHERE ordinal<? ORDER BY ordinal", (count,)
    )
    seen = 0
    for ordinal, *fields in rows:
        require(ordinal == seen, "noncontiguous committed prefix")
        for field in fields:
            payload = field.encode() if isinstance(field, str) else field
            require(isinstance(payload, bytes), "invalid committed event field")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
        seen += 1
    require(seen == count, "missing committed events")
    return digest.hexdigest()


def migrate_copy(copy, contract):
    from physical_prefix_accounting_candidate import PhysicalPrefixAccountingTracker

    verify(copy, contract["original_database"])
    require(database_head(copy) == contract["original_database_head"], "migration input head differs")
    require(contract["accounting_policy"] == POLICY, "physical accounting scope differs")
    with sqlite3.connect(copy) as connection:
        before = old_event_digest(connection, contract["original_database_head"]["committed_events"])
        current = connection.execute("SELECT v FROM meta WHERE k='schema'").fetchone()
        require(current is not None and json.loads(current[0]) == ORIGINAL_SCHEMA, "legacy schema differs")
        connection.execute(
            "UPDATE meta SET v=? WHERE k='schema'", (canonical(PhysicalPrefixAccountingTracker.SCHEMA),)
        )
    head = database_head(copy)
    expected = contract["original_database_head"]
    require(head == dict(expected, meta=dict(expected["meta"], schema=PhysicalPrefixAccountingTracker.SCHEMA)),
            "copy migration changed the committed head")
    tracker = PhysicalPrefixAccountingTracker.open(
        copy, expected_prediction_sha256=expected["meta"]["state"]["prediction_sha256"],
        expected_database_sha256=sha(copy),
    )
    return tracker, before


def run_bound_event(tracker, stream, torch, delivery_type, event, copy, contract, out, previous_digest):
    started = time.perf_counter()
    cpu_started = time.process_time()
    write(out / "transaction-start.json", dict(
        event_id=event["event_id"], ordinal=272, maximum_event_calls=1, accounting_policy=POLICY,
    ))
    with torch.inference_mode():
        result = stream.step([delivery_type(**item) for item in event["deliveries"]],
                             **{key: event[key] for key in ("frame_id", "reference_us", "decision_us", "event_id")})
    (out / "committed-prediction.json").write_bytes(result.prediction_json)
    (out / "committed-audit.json").write_bytes(result.tracking_audit_json)
    old_count = contract["original_database_head"]["committed_events"]
    require(not tracker.db.in_transaction, "transaction did not close")
    require(old_event_digest(tracker.db, old_count) == previous_digest, "committed event bytes changed")
    require(tracker.db.execute("SELECT count(*) FROM events").fetchone() == (old_count+1,), "event count differs")
    require(tracker.db.execute("SELECT event_id FROM events WHERE ordinal=?", (old_count,)).fetchone()
            == (event["event_id"],), "committed event differs")
    audit = json.loads(result.tracking_audit_json)
    ledger = tracker._storage_ledger()
    require(audit["prefix_storage_accounting"] == ledger, "recorded storage ledger differs")
    limits = contract["original_database_head"]["meta"]["config"]
    require(ledger["policy"] == POLICY and ledger["original_numeric_prefix_ceiling"] == limits["max_total_prefix_nodes"],
            "reported ceiling or policy differs")
    require(ledger["physical_prefix_records"] <= limits["max_total_prefix_nodes"]
            and audit["total_frontier"] <= limits["max_total_frontier"]
            and audit["search_steps"] <= limits["state"]["expansion_budget"]
            and audit["action_search_steps"] <= limits["state"]["paper_action_budget"], "numerical ceilings exceeded")
    tracker.close()
    head = database_head(copy)
    require(head["committed_events"] == 273 and head["last_event_id"] == event["event_id"], "reopened head differs")
    return dict(
        status="physical_accounting_event_committed", event_id=event["event_id"], event_ordinal=272,
        event_calls=1, historical_event_bytes_sha256=previous_digest, historical_events_unchanged=True,
        storage_ledger=ledger, search_steps=audit["search_steps"], action_search_steps=audit["action_search_steps"],
        post_transaction_head=head, diagnostic_copy=record(copy),
        transaction_wall_seconds=time.perf_counter()-started,
        transaction_CPU_seconds=time.process_time()-cpu_started,
        original_logical_budget_policy_used=False, independent_numeric_accepted=False, automatic_retry=False,
    )
