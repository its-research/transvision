"""Host-side synthetic admission for the teacher1337 two-stage container runner."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

IMAGE = (
    "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr"
    "@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
)
PAYLOAD = b"teacher1337 synthetic fixture\n"
STAGE = """
import hashlib
import os
from pathlib import Path
import sys
payload = bytes.fromhex(sys.argv[1])
assert hashlib.sha256(payload).hexdigest() == sys.argv[2]
for name in ('fixture', 'rename', 'unlink'):
    Path('/sealed', name).write_bytes(payload)
    os.chown(Path('/sealed', name), int(sys.argv[3]), int(sys.argv[4]))
os.chown('/output', 65534, 65534)
"""
COMPUTE = """
import errno
import hashlib
import os
from pathlib import Path
import socket
import sys

def denied(operation):
    try:
        operation()
    except OSError as exc:
        assert exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM, errno.EXDEV)
    else:
        raise AssertionError(operation)

assert os.getresuid() == os.getresgid() == (65534,) * 3
assert set(os.getgroups()) <= {65534}
status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
assert status['NoNewPrivs'].strip() == '1' and status['Seccomp'].strip() == '2'
assert all(int(status[key], 16) == 0 for key in ('CapEff', 'CapPrm', 'CapInh', 'CapAmb', 'CapBnd'))
assert {name for _, name in socket.if_nameindex()} == {'lo'}
assert len(Path('/proc/net/route').read_text().splitlines()) == 1
source = Path('/sealed/fixture')
assert hashlib.sha256(source.read_bytes()).hexdigest() == sys.argv[1]
denied(lambda: source.write_bytes(b'changed'))
denied(lambda: os.truncate(source, 0))
denied(lambda: Path('/sealed/rename').rename('/sealed/moved'))
denied(lambda: Path('/sealed/unlink').unlink())
denied(lambda: os.link(source, '/output/link'))
denied(lambda: Path('/sealed/new').mkdir())
denied(lambda: Path('/tmp/new').touch())
Path('/dev/shm/scratch').write_bytes(b'scratch')
Path('/output/result').write_bytes(source.read_bytes())
"""


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True)


def run_container(root, name, flags, code, args):
    cidfile = root / f"{name}.cid"
    with (root / f"{name}.stdout").open("xb") as stdout:
        with (root / f"{name}.stderr").open("xb") as stderr:
            result = subprocess.run(
                ["docker", "run", "--pull=never", "--restart=no", "--cidfile", str(cidfile),
                 *flags, "--entrypoint", "/usr/bin/python3.12", IMAGE, "-IB",
                 "-c", code, *args],
                stdout=stdout, stderr=stderr,
            )
    terminal = {"client_exit": result.returncode}
    if cidfile.exists():
        cid = cidfile.read_text().strip()
        inspected = json.loads(docker("inspect", cid))[0]
        terminal.update(container_id=cid, state=inspected["State"])
    (root / f"{name}.terminal.json").write_text(json.dumps(terminal, indent=2) + "\n")
    if result.returncode or terminal.get("state", {}).get("ExitCode") != 0:
        raise RuntimeError(f"{name} failed; see {root}")
    return inspected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="New private host-side evidence directory")
    args = parser.parse_args()
    root = args.evidence.resolve()
    root.mkdir(mode=0o700)
    sealed, output = root / "sealed", root / "output"
    sealed.mkdir(mode=0o755)
    output.mkdir(mode=0o755)

    sha = hashlib.sha256(PAYLOAD).hexdigest()

    run_container(root, "prepare", ["--network", "bridge", "-v", f"{sealed}:/sealed",
                                    "-v", f"{output}:/output"],
                  STAGE, [PAYLOAD.hex(), sha, str(os.getuid()), str(os.getgid())])
    expected = {"fixture": PAYLOAD, "rename": PAYLOAD, "unlink": PAYLOAD}
    assert {p.name: p.read_bytes() for p in sealed.iterdir()} == expected
    # Deliberately allow DAC writes so the test exercises the read-only mount.
    sealed.chmod(0o777)
    for path in sealed.iterdir():
        path.chmod(0o666)
    compute = run_container(
        root, "compute",
        ["--network", "none", "--read-only", "--user", "65534:65534",
         "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
         "-v", f"{sealed}:/sealed:ro", "-v", f"{output}:/output:rw"],
        COMPUTE, [sha],
    )
    mounts = {m["Destination"]: m["RW"] for m in compute["Mounts"]}
    assert mounts == {"/sealed": False, "/output": True}, mounts
    config = compute["HostConfig"]
    assert config["ReadonlyRootfs"] and config["NetworkMode"] == "none"
    assert {p.name: p.read_bytes() for p in sealed.iterdir()} == expected
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {"result": PAYLOAD}
    (root / "admission.json").write_text(json.dumps({
        "synthetic_only": True, "image": IMAGE, "input_sha256": sha,
        "output_sha256": hashlib.sha256((output / "result").read_bytes()).hexdigest(),
        "compute_mounts": mounts, "compute_exit": compute["State"]["ExitCode"],
        "four_gpu_worker_qualified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    main()
