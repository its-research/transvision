"""Verify every frozen factor byte and row, retaining only the selected sequence."""

from collections import Counter
import hashlib
import json
import os
import stat


def load_selected_factors(inputs, specifications, sequences, selected, expected_rows=225177):
    if selected not in sequences:
        raise ValueError("selected sequence outside the frozen event coverage")
    counts = Counter()
    selected_rows = []
    for spec in specifications:
        path = inputs / (spec["key"] + ".jsonl")
        digest = hashlib.sha256()
        total_bytes = 0
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size != spec["bytes"]:
                raise ValueError("original factor input type or size mismatch")
            for line in stream:
                total_bytes += len(line)
                if total_bytes > spec["bytes"]:
                    raise ValueError("original factor input exceeds registered size")
                digest.update(line)
                row = json.loads(line)
                sid = row["sequence_id"]
                if sid not in sequences or row["row"] != counts[sid]:
                    raise ValueError("factor source row mismatch")
                counts[sid] += 1
                if sid == selected:
                    selected_rows.append(row)
            after = os.fstat(stream.fileno())
        named = path.stat()
        for field in ("st_dev", "st_ino", "st_size", "st_ctime_ns", "st_mtime_ns"):
            if not getattr(before, field) == getattr(after, field) == getattr(named, field):
                raise ValueError("original factor input changed during readback")
        if total_bytes != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
            raise ValueError("original factor input SHA or EOF mismatch")
    if counts.keys() != sequences.keys() or counts.total() != expected_rows:
        raise ValueError("original full factor coverage changed")
    return {selected: selected_rows}
