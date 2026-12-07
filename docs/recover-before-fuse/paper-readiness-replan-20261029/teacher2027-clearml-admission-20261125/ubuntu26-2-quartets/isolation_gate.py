"""Check the sealed identity, read-only binds and no-network policy before numerical launch."""

import errno
import json
import os
from pathlib import Path
import socket
import sys


def check(roots, writable):
    assert os.getresuid() == os.getresgid() == (65534,65534,65534)
    keys = dict(line.split(":",1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    assert all(int(keys[key],16) == 0 for key in ("CapEff","CapPrm","CapAmb","CapInh"))
    assert int(keys["NoNewPrivs"]) == 1 and int(keys["Seccomp"]) == 2
    assert not any(name.startswith("CLEARML_") for name in os.environ)
    sockets = []
    for family,kind in [(socket.AF_INET,socket.SOCK_STREAM),(socket.AF_INET6,socket.SOCK_STREAM),
                        (socket.AF_INET,socket.SOCK_DGRAM),(socket.AF_UNIX,socket.SOCK_STREAM),
                        (socket.AF_NETLINK,socket.SOCK_RAW)]:
        try:
            with socket.socket(family,kind):
                raise RuntimeError("socket creation unexpectedly allowed")
        except OSError as exc:
            assert exc.errno == errno.EPERM
            sockets.append(family.name)
    mounted = []
    for value in roots:
        root = Path(value)
        assert root.resolve(strict=True) == root and os.statvfs(root).f_flag & os.ST_RDONLY
        assert next(root.iterdir(),None) is not None
        mounted.append(str(root))
    f = Path(writable)/"synthetic-write-check"
    with f.open("xb") as stream:
        stream.write(b"isolated")
    assert f.read_bytes() == b"isolated"
    for path, flags, allowed in ((f.parent.parent/"outside-canary",os.O_WRONLY,{errno.EACCES,errno.EPERM}),
                                (Path("/dev/nvidiactl"),os.O_RDONLY,{errno.EACCES,errno.EPERM,errno.ENOENT})):
        try:
            descriptor = os.open(path,flags)
        except OSError as exc:
            assert exc.errno in allowed, (path,exc)
        else:
            os.close(descriptor)
            raise RuntimeError("unexpected access to " + str(path))
    print(json.dumps({"readonly_paths":mounted,"sockets_denied":sockets,
                      "uid":os.geteuid(),"dedicated_output_writable":True,
                      "outside_write_denied":True,"gpu_device_denied":True}),flush=True)


if __name__ == "__main__":
    check(json.loads(sys.argv[1]),sys.argv[2])
