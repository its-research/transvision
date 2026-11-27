"""Run the sealed checks and a fixed exit-code control inside the numerical child."""
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid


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
    return dict(denied=denied, write_denied=writes)


def cuda_results():
    import torch
    assert torch.cuda.device_count() == 4
    driver = ctypes.CDLL("libcuda.so.1")
    assert driver.cuInit(0) == 0
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None) or driver.cuDeviceGetUuid
    rows = []
    for ordinal in range(4):
        device = ctypes.c_int(-1)
        raw = (ctypes.c_ubyte * 16)()
        assert driver.cuDeviceGet(ctypes.byref(device), ordinal) == 0
        assert get_uuid(ctypes.byref(raw), device) == 0
        observed = torch.tensor([ordinal + 2.], device="cuda:" + str(ordinal)).square().item()
        assert observed == (ordinal + 2) ** 2
        rows.append(dict(ordinal=ordinal, uuid="GPU-" + str(uuid.UUID(bytes=bytes(raw))),
                         name=torch.cuda.get_device_name(ordinal), result=observed))
    assert len({row["uuid"] for row in rows}) == 4
    return rows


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
    rows = cuda_results()
    witness = os.urandom(1024)
    (base / "witness.bin").write_bytes(witness)
    print(json.dumps(dict(**checks, descendant_ok=True, descendant_checks=descendant,
                          gpu_results=rows, cuda_devices=len(rows), sha256=hashlib.sha256(witness).hexdigest())))
