"""Measure the actual isolated program via Linux wait4, without changing parameters."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(name, data):
    with Path(name).open("x") as stream:
        json.dump(data,stream,allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def run(argv):
    start = time.monotonic()
    first = datetime.now(timezone.utc).isoformat()
    process = subprocess.Popen(argv,close_fds=True,stdin=subprocess.DEVNULL)
    write("worker-pid.json",{"pid":process.pid,"wrapper_pid":os.getpid(),"start_utc":first})
    while True:
        try:
            pid,status,usage = os.wait4(process.pid,0)
            break
        except InterruptedError:
            continue
    code = os.waitstatus_to_exitcode(status)
    process.returncode = code
    stop = datetime.now(timezone.utc).isoformat()
    write("usage.json", {"pid":pid,"start_utc":first,"end_utc":stop,"exit_code":code,
         "wall_seconds":time.monotonic()-start,"peak_rss_bytes":usage.ru_maxrss*1024,
         "user_cpu_seconds":usage.ru_utime,"system_cpu_seconds":usage.ru_stime})
    return 128-code if code < 0 else code


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
