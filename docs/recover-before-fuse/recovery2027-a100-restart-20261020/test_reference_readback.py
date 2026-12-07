"""Synthetic rejection controls only; not experimental acceptance evidence."""
import gzip
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from verify_downloaded_reference_parity import compare_events, file_sha


class ReadbackControls(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.database = Path(self.directory.name) / "candidate.sqlite"
        self.reference = Path(self.directory.name) / "reference.jsonl.gz"
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "CREATE TABLE events(event_id TEXT, prediction BLOB, audit BLOB)"
            )
            with gzip.open(self.reference, "wt") as stream:
                for index in range(452):
                    prediction = bytes([index % 256, 0, 255])
                    audit = f"full-audit-{index}".encode()
                    event_id = f"event-{index}"
                    connection.execute(
                        "INSERT INTO events VALUES(?,?,?)",
                        (event_id, prediction, audit),
                    )
                    stream.write(json.dumps({
                        "event_id": event_id,
                        "prediction_hex": prediction.hex(),
                        "audit_hex": audit.hex(),
                    }) + "\n")

    def mutate(self, statement):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(statement)

    def test_complete_bytes_pass_without_mutating_database(self):
        before = file_sha(self.database)
        result = compare_events(self.database, self.reference)
        self.assertEqual(result["events"], 452)
        self.assertEqual(result["event313"]["event_id"], "event-313")
        self.assertEqual(before, file_sha(self.database))

    def test_late_audit_corruption_rejected(self):
        self.mutate("UPDATE events SET audit=x'00' WHERE event_id='event-400'")
        with self.assertRaisesRegex(ValueError, "event bytes mismatch.*400"):
            compare_events(self.database, self.reference)

    def test_late_prediction_corruption_rejected(self):
        self.mutate("UPDATE events SET prediction=x'00' WHERE event_id='event-451'")
        with self.assertRaisesRegex(ValueError, "event bytes mismatch.*451"):
            compare_events(self.database, self.reference)

    def test_missing_final_event_rejected(self):
        self.mutate("DELETE FROM events WHERE event_id='event-451'")
        with self.assertRaisesRegex(ValueError, "missing database event"):
            compare_events(self.database, self.reference)

    def test_extra_event_rejected(self):
        self.mutate("INSERT INTO events VALUES('extra',x'00',x'00')")
        with self.assertRaisesRegex(ValueError, "extra database events"):
            compare_events(self.database, self.reference)

    def test_wrong_event_identity_rejected(self):
        self.mutate("UPDATE events SET event_id='wrong' WHERE event_id='event-400'")
        with self.assertRaisesRegex(ValueError, "event bytes mismatch"):
            compare_events(self.database, self.reference)


if __name__ == "__main__":
    unittest.main()
