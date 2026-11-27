"""Single supervised teacher2027 action diagnostic. Bind only after independent admission."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

BINDING = None
ORACLE = None

WORKER = "10.100.34.18-A100:gpu4,5,6,7"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
CACHE = Path("/clearml_agent_cache")
HOST_CACHE = Path("/home/ai-admin/.clearml/cache")
PRODUCTION = "rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c"
REL_DATABASE = "rank-2/0010/sequence-0.sqlite"
DATABASE = Path("/sealed.sqlite")
DB_SHA = "9eb5b4517c3cea4879949540f8d0ae9c59c693cde671c04aa600b15ce914f9e0"
DB_BYTES = 6011363328
FROZEN = Path("/Volumes/Data/test/recover-before-fuse")
CHECKPOINT = FROZEN / "artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint"
CHECKPOINT_SHA = "d8e0232501883401c70e66b3742ea1a1630f1405ed6faa28e800afbdabe84a3c"
ORACLE_SHA = "3ca3dc3a835561fceafdde2f439044101e21921d85fbae99d4e2f857203c5a09"
COLLECTOR_SHA = "6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98"
STAGE_ID = "00c2ff1dbc6b4c74aa738ca48498f71a"
STAGE_ENTRY = "782047e61d08d6ae0456bf652378980faf68050edbbfd4c91c516c8c9d894ae9"
PREP = "teacher2027-oracle-for-isolated-numeric-" + STAGE_ID + "/expanded"
PACKAGE_SHA = "3d4cbe7700a13f18767ec7f7964d1d3bb1fdc46c15872a4c042d6bfa1fd6ee48"
MANIFEST_SHA = "cb598a9f7c6216063ca4173fe778e8967bd7d2156ca3a77fe609e2d4b61d6c6a"
RECEIVER_SHA = "d58194c781d28a4343cf0056e3e4c08ac51418742621005860d8ea65500a7307"
PYTHON = "/usr/bin/python3.12"
BUILD_ID = "947293c63a6947244e5917909de136125fe62b01"
PROJECT = "Thesis/Recover-Before-Fuse/Diagnostics"


class ChildFailed(Exception):
    def __init__(self, signed_wait):
        self.signed_wait = signed_wait
        self.exit_code = 128 - signed_wait if signed_wait < 0 else signed_wait
        super().__init__(f"0010 action child wait={signed_wait}, supervisor_exit={self.exit_code}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def name(intent):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,55}", intent), "invalid intent")
    return "teacher2027 A100 0010 frozen CPU action diagnostic " + intent


def arguments():
    native = HOST_CACHE / PRODUCTION
    expanded = HOST_CACHE / PREP
    binds = [(native, Path("/teacher2027-original")), (native, CACHE / PRODUCTION),
             (native / REL_DATABASE, DATABASE), (expanded / "oracle-namespace", FROZEN),
             (expanded / "inputs", Path("/inputs")), (expanded, CACHE / PREP)]
    mounts = ["--mount type=bind,src=" + str(src) + ",dst=" + str(dst) + ",readonly" for src, dst in binds]
    return " ".join(["-e CLEARML_AGENT_FORCE_TASK_INIT=0", "-e CLEARML_FILES_HOST=http://10.100.34.118:8081",
                     "-e NVIDIA_DRIVER_CAPABILITIES=compute,utility", *mounts])


def registered(task_id, entry_sha, key, receipt_sha):
    require(re.fullmatch("[a-f0-9]{32}", task_id), "invalid ClearML task ID")
    task = Task.get_task(task_id=task_id)
    task.reload()
    require(str(task.status) == "completed" and task.data.last_worker == WORKER
            and task.data.to_dict()["container"]["image"] == IMAGE, f"unqualified task {task_id}")
    source = task.data.script.diff
    require(digest(source.encode()) == entry_sha, f"script registration changed {task_id}")
    a = task.artifacts[key]
    uri = urlsplit(a.url)
    size = a.size
    require(uri.scheme == "http" and uri.netloc in {"10.100.34.118:8081", "10.100.35.118:8081"}
            and not uri.query and not uri.fragment and 0 < size <= 2**20
            and re.fullmatch("[a-f0-9]{64}", receipt_sha) and a.hash == receipt_sha, "untrusted receipt")
    registration = (a.url, a.size, a.hash)
    configured = urlsplit(Session.get_files_server_host())
    require(configured.scheme == "http" and configured.netloc in {"10.100.34.118:8081", "10.100.35.118:8081"}
            and configured.path in ("", "/"), "untrusted ClearML files endpoint")
    with requests.Session() as connection:
        connection.trust_env = False
        with connection.get(uri._replace(netloc=configured.netloc).geturl(), stream=True, allow_redirects=False,
                            headers=Session().add_auth_headers({"Accept-Encoding": "identity"}),
                            timeout=(10, 45)) as response:
            require(response.status_code == 200, f"unreadable receipt {key}")
            raw = bytearray()
            for chunk in response.iter_content(65536):
                raw.extend(chunk)
                require(len(raw) <= size, "receipt exceeds registered size")
    require(len(raw) == size and digest(raw) == receipt_sha, "receipt mismatch")
    task.reload()
    a = task.artifacts[key]
    require(str(task.status) == "completed" and (a.url, a.size, a.hash) == registration,
            "receipt registration changed")
    return json.loads(raw), source


def verify_preparation(prep):
    allowed = {"GPU-4c2f5864-985f-a768-63f4-8e018a8722fb", "GPU-decfb0b5-3433-6a46-d51f-e3e295928133",
               "GPU-fb345e2e-e231-9037-fbd3-ba0218db9997", "GPU-fca4bf43-c561-4454-5a83-74680cf58784"}
    rows = prep["gpu_results"]
    require(prep["phase"] == "preparation" and prep["cuda_devices"] == 4 and prep["assigned_compute_processes"] == []
            and len(prep["physical_uuids"]) == 4 and set(prep["physical_uuids"]) == allowed
            and len(rows) == 4 and {r["uuid"] for r in rows} == allowed and {r["ordinal"] for r in rows} == set(range(4))
            and all(r["name"] == "NVIDIA A100-PCIE-40GB" and r["result"] == (r["ordinal"] + 2)**2 for r in rows),
            "preparation did not demonstrate arithmetic on all four assigned idle A100 cards")


def prerequisites(b):
    name(b["intent"])
    require(len({STAGE_ID, b["producer_id"], b["reader_id"]}) == 3, "duplicate stage identities")
    stage, _ = registered(STAGE_ID, STAGE_ENTRY, "oracle-preparation", b["stage_receipt_sha256"])
    gate, script = registered(b["producer_id"], b["producer_entry_sha256"], "admission",
                              b["producer_receipt_sha256"])
    reader, _ = registered(b["reader_id"], b["reader_entry_sha256"], "independent-admission-readback",
                           b["reader_receipt_sha256"])
    require(stage["task_id"] == STAGE_ID and stage["worker"] == WORKER and stage["image"] == IMAGE
            and stage["receiver_exit"] == 0 and stage["receiver_sha256"] == RECEIVER_SHA
            and stage["numerical_started"] is False and stage["registered"]["task"] == "98b1b028defb433a947781c9b0b0c59f"
            and stage["registered"]["key"] == "teacher2027-final-oracle-inputs"
            and stage["registered"]["sha256"] == PACKAGE_SHA and stage["registered"]["bytes"] == 3053823815
            and stage["receive_proof"] == {"package_sha256": PACKAGE_SHA, "manifest_sha256": MANIFEST_SHA,
                                          "payload_members_verified": 32748}
            and stage["expanded_paths"] == {key: str(CACHE / PREP / key) for key in ("oracle-namespace", "runner", "inputs")},
            "preparation proof mismatch")
    expected_paths = ["/teacher2027-original", str(CACHE / PRODUCTION)]
    require(gate["task"] == b["producer_id"] and gate["prep_exit"] == 0 and gate["actual_exit"] == 0 and gate["negative_exit"] == 37
            and gate["pass"] is True and gate["descendant_ok"] is True and gate["synthetic_only"] is True
            and gate["numeric"] is False and gate["read_only_paths"] == expected_paths
            and gate["denied"] == {key: 1 for key in ("tcp4", "tcp6", "udp", "unix", "netlink")},
            "device gate failed")
    cpu_check = {"sqlite_rows": 3, "dot": 11.0, "sqlite_sum": 6}
    verify_preparation(gate["prep"])
    require(json.loads(gate["prep_stdout"].splitlines()[-1]) == gate["prep"], "preparation stdout mismatch")
    require(gate["sealed_child_uses_cuda"] is False and gate["sealed_child_numeric"] == cpu_check,
            "missing sealed CPU arithmetic and database result")
    rows = gate["prep"]["gpu_results"]
    outer = CACHE / ("teacher2027-process-gate-" + b["producer_id"]) / "external-canary"
    denied = {str(outer / "sentinel"): 13, str(outer / "new"): 13, "/dev/zero": 13}
    gpu_denials = {f"/dev/{node}:{mode}": 13 for node in ("nvidia4", "nvidia5", "nvidia6", "nvidia7",
                                                          "nvidiactl", "nvidia-uvm") for mode in ("read", "read_write")}
    require(gate["gpu_access_denied"] == gpu_denials, "sealed CPU has GPU device access")
    require(gate["external_sentinel_unchanged"] is True and gate["write_denied"] == denied
            and gate["descendant_checks"] == {"denied": gate["denied"], "write_denied": denied,
                                              "gpu_access_denied": gpu_denials},
            "sealed child write-denial evidence mismatch")
    require(reader["reader_id"] == b["reader_id"] and reader["producer_id"] == b["producer_id"]
            and reader["producer_entry_sha256"] == b["producer_entry_sha256"]
            and reader["sha256"] == b["producer_receipt_sha256"] and reader["key"] == "admission"
            and reader["full_registered_readback"] is True and reader["producer_status"] == "completed"
            and reader["witness_bytes"] == 1024 and reader["witness_sha256"] == gate["sha256"]
            and reader["actual_exit"] == 0 and reader["negative_exit"] == 37 and reader["descendant_ok"] is True
            and reader["read_only_paths"] == expected_paths and reader["synthetic_only"] is True
            and reader["numeric_acceptance"] is False, "independent reader failed")
    require(reader["prep_gpu_results"] == rows and reader["prep_exit"] == 0
            and reader["prep_physical_uuids"] == gate["prep"]["physical_uuids"]
            and reader["prep_assigned_compute_processes"] == [] and reader["gpu_access_denied"] == gpu_denials
            and re.fullmatch("[a-f0-9]{64}", reader["independent_sqlite_sha256"])
            and reader["sealed_child_numeric"] == cpu_check
            and reader["sealed_child_uses_cuda"] is False and reader["independently_read_external_sentinel"] is True
            and reader["witness_mount_read_only_xfs"] is True and reader["approved_devices"] == {"/dev/null": [1, 3]},
            "split reader did not independently verify preparation GPUs and sealed CPU scope")
    files = [ast.literal_eval(n.value) for n in ast.parse(script).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "FILES" for t in n.targets)]
    require(len(files) == 1, "cannot identify admitted restriction launcher")
    launcher = files[0]["restrict_child.py"]
    require(digest(launcher.encode()) == b["filter_sha256"], "admitted filter bytes changed")
    require(digest(files[0]["prep.py"].encode()) == b["prep_sha256"], "admitted GPU preparation entry changed")
    return files[0]


def check_inputs():
    rows = [row.split() for row in Path("/proc/self/mountinfo").read_text().splitlines()]
    for mount in [DATABASE, FROZEN, Path("/inputs"), CACHE / PREP, Path("/teacher2027-original"), CACHE / PRODUCTION]:
        matches = [fields for fields in rows if fields[4] == str(mount)]
        require(len(matches) == 1 and "ro" in matches[0][5].split(",")
                and matches[0][matches[0].index("-") + 1] == "xfs", f"required read-only XFS bind at {mount}")
    require(DATABASE.samefile(Path("/teacher2027-original") / REL_DATABASE)
            and DATABASE.samefile(CACHE / PRODUCTION / REL_DATABASE) and DATABASE.stat().st_size == DB_BYTES
            and file_sha(DATABASE) == DB_SHA, "wrong native 0010 database")
    manifest = (CACHE / PREP / "member-sha256.json").read_bytes()
    require(digest(manifest) == MANIFEST_SHA, "staged manifest changed")
    records = json.loads(manifest)
    require(len(records) == 32748, "wrong staged manifest count")
    for prefix, root in (("oracle-namespace/", FROZEN), ("inputs/", Path("/inputs"))):
        expected = {Path(key[len(prefix):]): value for key, value in records.items() if key.startswith(prefix)}
        require(bool(expected), "empty staged namespace")
        observed = set()
        for path in root.rglob("*"):
            require(not path.is_symlink(), f"unexpected link in {root}")
            if path.is_dir():
                continue
            relative = path.relative_to(root)
            record = expected[relative]
            require(path.is_file() and path.stat().st_size == record["bytes"] and file_sha(path) == record["sha256"],
                    f"staged file changed {relative}")
            observed.add(relative)
        require(observed == expected.keys(), "incomplete staged namespace")
    require(file_sha(CHECKPOINT) == CHECKPOINT_SHA, "checkpoint hash mismatch")


def interpreter_build_id(path):
    # Linux x86-64 ELF PT_NOTE contains the GNU build ID. No binutils dependency in the image.
    elf = Path(path).read_bytes()
    require(elf[:7] == b"\x7fELF\x02\x01\x01", "expected little-endian ELF64 interpreter")
    phoff = struct.unpack_from("<Q", elf, 32)[0]
    entsize, count = struct.unpack_from("<HH", elf, 54)
    ids = []
    for i in range(count):
        entry = phoff + i * entsize
        if struct.unpack_from("<I", elf, entry)[0] != 4:
            continue
        start = struct.unpack_from("<Q", elf, entry + 8)[0]
        size = struct.unpack_from("<Q", elf, entry + 32)[0]
        end = start + size
        while start + 12 <= end:
            namesz, descsz, kind = struct.unpack_from("<III", elf, start)
            start += 12
            owner = elf[start:start + namesz]
            start += (namesz + 3) & ~3
            descriptor = elf[start:start + descsz]
            start += (descsz + 3) & ~3
            require(start <= end, "malformed ELF note in interpreter")
            if owner == b"GNU\x00" and kind == 3:
                ids.append(descriptor.hex())
    require(len(ids) == 1, "missing or ambiguous interpreter build ID")
    return ids[0]


def child_env(work):
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work),
           "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def supervise(task, destination, binding):
    result = {"task_id": task.id, "worker": WORKER, "image": IMAGE, "binding": binding, "sequence": "0010",
              "numerical_acceptance": False, "action_diagnostic_completed": False, "child_started": False,
              "execution_scope": "four assigned A100 cards in preparation; frozen CPU oracle in sealed child",
              "actual_exit": None, "normalized_exit": None, "diagnostic_oracle_sha256": ORACLE_SHA}
    try:
        files = prerequisites(binding)
        launcher = files["restrict_child.py"]
        prep_script = destination / "prep.py"
        prep_script.write_bytes(files["prep.py"].encode())
        prep_script.chmod(0o444)
        with (destination / "prep.stdout").open("xb") as out, (destination / "prep.stderr").open("xb") as err:
            preparation = subprocess.run([sys.executable, "-IB", str(prep_script)], stdin=subprocess.DEVNULL,
                                         stdout=out, stderr=err, close_fds=True, check=False)
        result["preparation_exit"] = preparation.returncode
        require(preparation.returncode == 0, f"GPU preparation exited with {preparation.returncode}")
        proof = json.loads((destination / "prep.stdout").read_bytes().splitlines()[-1])
        verify_preparation(proof)
        result["gpu_preparation"] = proof
        check_inputs()
        require(digest(ORACLE.encode()) == ORACLE_SHA, "frozen diagnostic source mismatch")
        work = destination / "child"
        work.mkdir(mode=0o700)
        os.chown(work, 65534, 65534)
        env = child_env(work)
        version = subprocess.check_output([PYTHON, "-IB", "--version"], env=env, text=True).strip()
        build = interpreter_build_id(PYTHON)
        result.update(python=PYTHON, version=version, build_id=build)
        require(version == "Python 3.12.3" and build == BUILD_ID, "frozen interpreter mismatch")
        filter_path = destination / "restrict_child.py"
        filter_path.write_text(launcher)
        filter_path.chmod(0o444)
        oracle = destination / "action.py"
        oracle.write_bytes(ORACLE.encode())
        oracle.chmod(0o444)
        cmd = [PYTHON, "-IB", str(filter_path), "--writable", str(work), "--",
               PYTHON, "-IBu", "-X", "faulthandler", str(oracle), COLLECTOR_SHA, DB_SHA]
        with (destination / "action.stdout").open("xb") as stdout, (destination / "action.stderr").open("xb") as stderr:
            child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                     close_fds=True, env=env, cwd=work)
            result["child_started"] = True
            rc = child.wait()
        result.update(actual_exit=rc, signal=-rc if rc < 0 else None, normalized_exit=128-rc if rc < 0 else rc)
        if rc != 0:
            raise ChildFailed(rc)
        last = None
        with (destination / "action.stdout").open("rb") as stream:
            for line in stream:
                if line.strip():
                    last = line
        final = json.loads(last)
        require(final["sequence"] == "0010" and final["database_sha256"] == DB_SHA
                and final["action_diagnostic_completed"] is True and final["action"]["events"] == 124
                and final["action"]["database_sha256"] == DB_SHA
                and final["action"]["capacity_undecided_counted_as_optimal"] is False
                and final["action"]["bounded_search_gap_and_shared_budget_verified"] is True, "action report mismatch")
        result.update(action_diagnostic_completed=True, final_report=final)
    finally:
        failure = sys.exc_info()[1]
        if failure is not None:
            result.update(failure_type=type(failure).__name__, failure_message=str(failure))
        logs = [destination / k for k in ("prep.stdout", "prep.stderr", "action.stdout", "action.stderr")
                if (destination / k).is_file()]
        result["logs"] = {p.name: dict(bytes=p.stat().st_size, sha256=file_sha(p)) for p in logs}
        receipt = destination / "action-diagnostic.json"
        dump(receipt, result)
        publication_errors = []
        for path in (receipt, *logs):
            try:
                require(task.upload_artifact(path.name, artifact_object=path, wait_on_upload=True, retries=0),
                        f"artifact upload failed for {path.name}")
            except Exception as exc:
                publication_errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
        try:
            task.flush(wait_for_uploads=True)
        except Exception as exc:
            publication_errors.append(f"flush: {type(exc).__name__}: {exc}")
        print(json.dumps(dict(result, publication_errors=publication_errors), allow_nan=False), flush=True)
        if publication_errors:
            dump(destination / "publication-failure.json", publication_errors)
            if failure is None:
                raise RuntimeError("Evidence publication incomplete")


def main():
    require(isinstance(BINDING, dict) and isinstance(ORACLE, str), "template must be bound before use")
    intent = BINDING["intent"]
    title = name(intent)
    task = Task.init(project_name=PROJECT, task_name=title, reuse_last_task_id=False,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     output_uri="http://10.100.34.118:8081")
    task.reload()
    container = task.data.to_dict()["container"]
    require(task.id == os.environ.get("CLEARML_TASK_ID") and task.data.last_worker == WORKER and task.name == title
            and container["image"] == IMAGE and container["arguments"] == arguments()
            and file_sha(Path(__file__)) == digest(task.data.script.diff.encode()), "unexpected execution")
    # A duplicated task for this intent cannot start numerical work, even on another controller.
    destination = CACHE / ("teacher2027-frozen-0010-action-" + intent)
    destination.mkdir(mode=0o755, exist_ok=False)
    destination.chmod(0o755)
    try:
        supervise(task, destination, BINDING)
    except ChildFailed as failure:
        try:
            task.mark_failed(ignore_errors=False, status_reason="action_child_exit",
                             status_message=str(failure))
        except Exception as exc:
            print(f"ClearML status publication failed: {exc}", file=sys.stderr, flush=True)
        # ClearML Agent receives 139 on SIGSEGV; the receipt retains the signed -11.
        raise SystemExit(failure.exit_code) from failure
    task.close()


if __name__ == "__main__":
    main()
