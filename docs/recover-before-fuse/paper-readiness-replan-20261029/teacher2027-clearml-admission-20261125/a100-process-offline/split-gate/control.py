"""Run the sealed checks and a fixed exit-code control inside the numerical child."""
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import sqlite3


def check_denials(parent):
    denied = {}
    for name, family, kind in (
        ("tcp4", socket.AF_INET, socket.SOCK_STREAM),
        ("tcp6", socket.AF_INET6, socket.SOCK_STREAM),
        ("udp", socket.AF_INET, socket.SOCK_DGRAM),
        ("unix", socket.AF_UNIX, socket.SOCK_STREAM),
        ("netlink", socket.AF_NETLINK, socket.SOCK_RAW),
    ):
        try:
            with socket.socket(family, kind):
                raise RuntimeError("unexpected socket: " + name)
        except OSError as exc:
            assert exc.errno == errno.EPERM
            denied[name] = exc.errno
    writes = {}
    outside = parent / "external-canary"
    for path, flags in [(outside / "sentinel", os.O_WRONLY), (outside / "new", os.O_CREAT | os.O_EXCL | os.O_WRONLY),
                        (Path("/dev/zero"), os.O_WRONLY)]:
        try:
            handle = os.open(path, flags)
        except OSError as exc:
            assert exc.errno == errno.EACCES, (path, exc)
            writes[str(path)] = exc.errno
        else:
            os.close(handle)
            raise RuntimeError("unexpected writable path: " + str(path))
    # Read-only opens also fail for the otherwise visible GPU character devices.
    other = {}
    for node in ("nvidia4", "nvidia5", "nvidia6", "nvidia7", "nvidiactl", "nvidia-uvm"):
        path = "/dev/" + node
        for label, flag in [("read", os.O_RDONLY), ("read_write", os.O_RDWR)]:
            try:
                fd = os.open(path, flag | os.O_CLOEXEC)
            except OSError as exc:
                assert exc.errno == errno.EACCES, (path, exc)
                other[path + ":" + label] = exc.errno
            else:
                os.close(fd)
                raise RuntimeError("GPU accessible to scientific child " + path)
    return dict(denied=denied, write_denied=writes, gpu_access_denied=other)


if __name__ == "__main__":
    mode = sys.argv[1]
    base = Path(sys.argv[2])
    checks = check_denials(base.parent)
    if mode == "descendant":
        print(json.dumps(checks))
        sys.exit(0)
    if mode == "negative":
        sys.exit(37)
    assert mode == "positive"
    nested = subprocess.run([sys.executable, "-IB", __file__, "descendant", str(base)],
                            capture_output=True, text=True, check=True, close_fds=True)
    descendant = json.loads(nested.stdout)
    assert descendant == checks
    with open("/dev/null", "r+b") as null:
        assert null.write(b"synthetic") == 9
    import numpy as np
    assert np.array_equal(np.eye(2) @ np.ones(2), np.ones(2))
    db = base / "canary.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("create table samples(x integer primary key)")
        conn.executemany("insert into samples values(?)", [(1,), (2,), (3,)])
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
        count, total = conn.execute("select count(*), sum(x) from samples").fetchone()
    dot = float(np.dot([1., 2.], [3., 4.]))
    assert (count, total, dot) == (3, 6, 11.0) and "torch" not in sys.modules
    numeric = dict(sqlite_rows=count, sqlite_sum=total, dot=dot)
    witness = os.urandom(1024)
    (base / "witness.bin").write_bytes(witness)
    print(json.dumps(dict(**checks, descendant_ok=True, descendant_checks=descendant,
                          sealed_child_uses_cuda=False, sealed_child_numeric=numeric, sha256=hashlib.sha256(witness).hexdigest())))
