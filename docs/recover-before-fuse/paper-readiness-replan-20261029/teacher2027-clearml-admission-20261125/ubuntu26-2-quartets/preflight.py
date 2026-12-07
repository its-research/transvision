"""ClearML resource and synthetic control for the ubuntu26-2 quartet route."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from clearml import Task

FILES = None
WORKER = "ubuntu26-2:gpu4,5,6,7"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
CACHE = Path("/clearml_agent_cache")


def main():
    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",
                     task_name="teacher2027 ubuntu26-2 quartet resource and software admission once",
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False, output_uri="http://10.100.34.118:8081")
    task.reload()
    assert task.id == os.environ["CLEARML_TASK_ID"] and task.data.last_worker == WORKER
    assert task.data.to_dict()["container"]["image"] == IMAGE
    entry = task.data.script.diff.encode()
    assert Path(__file__).read_bytes() == entry
    assert CACHE.resolve(strict=True) == CACHE
    candidates = [line.split(" - ", 1) for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    mounts = [(left.split(), right.split()) for left, right in candidates
              if left.split()[4] == str(CACHE)]
    assert len(mounts) == 1
    left, right = mounts[0]
    assert right[0] in {"ext4", "xfs"} and "rw" in left[5].split(",")
    assert os.statvfs(CACHE).f_bavail > 0
    root = Path(tempfile.mkdtemp(prefix="teacher2027-quartet-check-", dir=CACHE))
    try:
        for name, source in FILES.items():
            assert Path(name).name == name
            (root / name).write_bytes(source)
        result = subprocess.run([sys.executable, "-Bu", "software_check.py"], cwd=root, check=False)
        report_path = root / "preflight-result.json"
        assert report_path.is_file(), result.returncode
        assert json.loads(report_path.read_bytes())["synthetic_checks_passed"] == (result.returncode == 0)
        assert task.upload_artifact("quartet-preflight", artifact_object=report_path,
                                    wait_on_upload=True, retries=0)
        task.flush(wait_for_uploads=True)
        result.check_returncode()
    finally:
        print(json.dumps({"task_id": task.id, "evidence_path": str(root),
                          "entry_sha256": hashlib.sha256(entry).hexdigest()}), flush=True)
    task.close()


if __name__ == "__main__":
    main()
