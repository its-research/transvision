"""One terminal readback on a Linux worker; only reads the completed source Task."""
import hashlib
import json
import math
import re
import sys
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

SOURCE = "6d85e7a9b9b5432aad6ecb5befb9b770"
ENTRY_SHA = "1a96d33d6ad072bf2185fcd6510c37f7967588a28581d206f3320660e7f523cc"
SEQS = ("0025", "0033", "0016", "0018")
EVENT_COUNTS = (172, 189, 143, 149)
VARIANTS = ("baseline", "optimized")
TIMINGS = ("structure", "action", "targets")
HOSTS = {"10.100.34.118:8081", "10.100.35.118:8081"}


def registration(task, key):
    item = task.artifacts[key]
    return item.url, item.size, item.hash


def read(task, session, http, host, key, expected=None, parse=False):
    url, size, sha = registration(task, key)
    uri = urlsplit(url)
    assert uri.scheme == "http" and uri.netloc in HOSTS and not (uri.query or uri.fragment)
    assert type(size) is int and size >= 0 and re.fullmatch("[0-9a-f]{64}", sha)
    if expected is not None:
        assert (size, sha) == expected, key
    h = hashlib.sha256()
    length = 0
    body = bytearray()
    headers = session.add_auth_headers({"Accept-Encoding": "identity"})
    with http.get(uri._replace(netloc=host).geturl(), headers=headers, stream=True,
                  allow_redirects=False, timeout=(15, 90)) as response:
        assert response.status_code == 200, (key, response.status_code)
        for chunk in response.iter_content(1024 ** 2):
            length += len(chunk)
            assert length <= size, key
            h.update(chunk)
            if parse:
                body.extend(chunk)
    assert (length, h.hexdigest()) == (size, sha), key
    print(json.dumps(dict(readback_key=key, bytes=size, sha256=sha)), flush=True)
    return json.loads(body) if parse else None


def main():
    if sys.platform != "linux" or not __debug__:
        raise RuntimeError("Linux with assertions required")
    session = Session()
    host = urlsplit(session.get_files_server_host()).netloc
    assert host in HOSTS
    task = Task.get_task(task_id=SOURCE)
    assert str(task.status) == "completed" and task.data.last_worker == "ubuntu26-2:gpu4,5,6,7"
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == ENTRY_SHA
    keys = {"isolation-proof"} | {v + "-steps" for v in VARIANTS}
    keys.update(f"{v}-{s}-{k}" for v in VARIANTS for s in SEQS
                for k in ("report", "usage", "stdout", "stderr"))
    all_keys = keys | {"quartet-comparison"}
    regs = {k: registration(task, k) for k in all_keys}
    with requests.Session() as http:
        http.trust_env = False
        summary = read(task, session, http, host, "quartet-comparison", parse=True)
        assert summary["task_id"] == SOURCE and tuple(summary["sequences"]) == SEQS
        assert tuple(summary["variant_order"]) == VARIANTS and summary["processes_per_variant"] == 4
        assert summary["semantic_atol"] == summary["semantic_rtol"] == 1e-8
        assert summary["factor_atol"] == summary["factor_rtol"] == 1e-4
        assert summary["excluded_timing_fields"] == [f"independent_report.{s}.elapsed_seconds" for s in TIMINGS]
        entries = summary["evidence"]
        assert len(entries) == len(keys) and {e["key"] for e in entries} == keys
        payloads = {}
        for e in entries:
            key = e["key"]
            payloads[key] = read(task, session, http, host, key, (e["bytes"], e["sha256"]),
                                 parse=key.endswith(("-usage", "-report")))
    for sid, events in zip(SEQS, EVENT_COUNTS):
        reports = []
        for v in VARIANTS:
            report = payloads[f"{v}-{sid}-report"]
            for section in TIMINGS:
                value = report["independent_report"][section].pop("elapsed_seconds")
                assert type(value) in (int, float) and math.isfinite(value) and value >= 0
            reports.append(report)
            usage = payloads[f"{v}-{sid}-usage"]
            measured = summary[v]["sequences"][sid]
            assert usage["exit_code"] == 0 and usage["peak_rss_bytes"] > 0
            assert all(measured[k] == value for k, value in usage.items())
            assert measured["events"] == events
        assert reports[0] == reports[1], sid
    assert summary["science_report_equal_excluding_stage_timing"] is True
    task.reload()
    assert str(task.status) == "completed" and all(registration(task, k) == regs[k] for k in regs)
    for v in VARIANTS:
        print(json.dumps(dict(variant=v, measurements=summary[v])), flush=True)
    print(json.dumps(dict(source=SOURCE, sequences=SEQS, files_verified=len(regs),
                          reports_equal=True, whole_comparison_wall=summary["whole_comparison_wall"])), flush=True)


if __name__ == "__main__":
    main()
