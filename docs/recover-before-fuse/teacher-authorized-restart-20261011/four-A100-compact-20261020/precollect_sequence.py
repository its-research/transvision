"""Read one uploaded teacher sequence without changing its running task.

Requires all three registered archive/index/readback artifacts. This is only
transport evidence; the frozen full terminal collector remains mandatory.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil

from collect_with_precollection import load_collector, physical

ROOT = Path(__file__).resolve().parent
TASK_ID = "2642a57055da45d19d817b131d84fac1"


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("sequence")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert re.fullmatch(r"[0-9]{4}", args.sequence)
    output = physical(args.output)
    assert output.is_relative_to(Path("/Volumes/Data/test/recover-before-fuse"))
    collector = load_collector()
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests

    task = Task.get_task(task_id=TASK_ID)
    submission = json.loads((ROOT / "submission.json").read_text())
    assert submission["task_id"] == TASK_ID
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == submission["plan"]["bootstrap_sha256"]
    keys = [k for k in task.artifacts if re.fullmatch(r"replay-rank[0-3]-sequence" + args.sequence, k)]
    assert len(keys) == 1, "sequence archive not registered uniquely"
    key = keys[0]
    names = [key + "-storage", key + "-byte-readback", key]
    assert all(n in task.artifacts for n in names), "registered storage/readback artifacts still pending"
    rows = {n: {"uri": task.artifacts[n].url, "hash": task.artifacts[n].hash,
                "content_size": task.artifacts[n].size} for n in names}
    output.mkdir(parents=True, exist_ok=True)
    needed = sum(v["content_size"] for n, v in rows.items() if not (output / n).exists())
    assert shutil.disk_usage(output).free > needed
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        for name in names:
            row, path = rows[name], physical(output / name)
            if path.exists():
                assert path.is_file() and path.stat().st_size == row["content_size"]
                assert collector.sha(path) == row["hash"]
            else:
                collector.download(http, row, path)
    record = json.loads((output / names[0]).read_text())
    proof = json.loads((output / names[1]).read_text())
    assert record["task_id"] == proof["task_id"] == TASK_ID
    assert record["artifact"] == proof["artifact"] == key
    assert record["sequence_id"] == args.sequence
    assert key == f"replay-rank{record['rank']}-sequence{args.sequence}"
    assert record["archive_member_root"] == f"rank-{record['rank']}/{args.sequence}"
    assert record["archive_bytes"] == proof["bytes"] == rows[key]["content_size"]
    assert record["archive_sha256"] == proof["sha256"] == rows[key]["hash"]
    assert record["remote_full_byte_readback"] is True and proof["full_remote_byte_readback"] is True
    assert record["scientific_acceptance"] is False
    members = [str(collector.relative_name(m["path"])) for m in record["members"]]
    assert len(members) == len(set(members))
    assert {"receipt.json", "plan.json", "audit.jsonl", "predictions.jsonl", "resources.json", "timings.json"} <= set(members)
    assert sum(n.endswith(".sqlite") for n in members) == 1
    assert not any(n.endswith(("-journal", "-wal", "-shm")) for n in members)
    verified = collector.verify_archive(output / key, record)
    task.reload()
    for name, row in rows.items():
        a = task.artifacts[name]
        assert (a.url, a.hash, a.size) == (row["uri"], row["hash"], row["content_size"])
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "task": TASK_ID,
              "task_status": str(task.status), "sequence": args.sequence,
              "scope": "registered single-sequence archive precollection only",
              "verification": verified,
              "artifacts": {n: {"bytes": v["content_size"], "sha256": v["hash"]} for n, v in rows.items()},
              "full_teacher_accepted": False, "scientific_acceptance": False,
              "teacher_modified": False}
    text = json.dumps(result, indent=2) + "\n"
    (output / ("sequence" + args.sequence + "-readback.json")).write_text(text)
    (ROOT / ("sequence" + args.sequence + "-precollection-20261021.json")).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
