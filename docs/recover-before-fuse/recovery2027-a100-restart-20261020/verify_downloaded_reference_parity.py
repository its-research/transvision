"""Read-only validation of terminal downloaded SQLite against the pinned 112 output.

This compares stored bytes independently of replay code. It does not qualify
the original scientific baseline or prove isolation of performance measurements.
"""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3

REFERENCE_SHA = "d3f1ce276cdfa5f188ba58725b18eb93817ed4e322db46c558e47510fdb8eb5d"
EVENTS = 452


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_events(database, reference):
    """Bounded-memory comparison; require every event and reject extras."""
    uri = Path(database).resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchall()
        if integrity != [("ok",)]:
            raise ValueError(("SQLite integrity", integrity))
        rows = connection.execute(
            "SELECT event_id,prediction,audit FROM events ORDER BY rowid"
        )
        digest = hashlib.sha256()
        count = 0
        event313 = None
        with gzip.open(reference, "rb") as stream:
            for index, line in enumerate(stream):
                digest.update(line)
                expected = json.loads(line)
                row = rows.fetchone()
                if row is None:
                    raise ValueError(("missing database event", index))
                wanted = (
                    expected["event_id"],
                    bytes.fromhex(expected["prediction_hex"]),
                    bytes.fromhex(expected["audit_hex"]),
                )
                if row != wanted:
                    raise ValueError(("event bytes mismatch", index, row[0]))
                if index == 313:
                    event313 = {
                        "event_id": row[0],
                        "prediction_sha256": hashlib.sha256(row[1]).hexdigest(),
                        "audit_sha256": hashlib.sha256(row[2]).hexdigest(),
                    }
                count += 1
        if rows.fetchone() is not None:
            raise ValueError("extra database events")
        if count != EVENTS:
            raise ValueError(("incomplete reference", count, EVENTS))
    return {
        "events": count,
        "reference_plain_sha256": digest.hexdigest(),
        "event313": event313,
        "prediction_and_full_audit_bytes_equal": True,
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--producer-result", type=Path, required=True)
    parser.add_argument("--artifact-sha256", required=True)
    args = parser.parse_args()
    # Never recover a live/incomplete SQLite or ignore pending transactions.
    for suffix in ("-journal", "-wal", "-shm"):
        if Path(str(args.database) + suffix).exists():
            raise ValueError(("SQLite sidecar requires separate audit", suffix))
    producer = json.loads(args.producer_result.read_text())
    if not (
        producer.get("execution_completed") is True
        and producer.get("parity_passed") is True
        and producer.get("events") == EVENTS
        and producer.get("verified_events") == EVENTS
        and producer.get("reference") == "user_designated_112_full452"
        and producer.get("native_threads") == 8
    ):
        raise ValueError("producer result is incomplete or has wrong contract")
    database_sha = file_sha(args.database)
    if database_sha != args.artifact_sha256:
        raise ValueError("download differs from registered artifact SHA")
    if database_sha != producer["database_sha256"]:
        raise ValueError("download differs from producer database SHA")
    result = compare_events(args.database, args.reference)
    if result["reference_plain_sha256"] != REFERENCE_SHA:
        raise ValueError("reference differs from user-designated 112 result")
    if file_sha(args.database) != database_sha:
        raise ValueError("database changed during readback")
    result.update(
        database_sha256=database_sha,
        independent_stored_output_readback_passed=True,
        original_baseline_qualified_events=314,
        user_designated_reference_remaining_events=138,
        full_scientific_acceptance=False,
        isolated_performance_comparison=False,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
