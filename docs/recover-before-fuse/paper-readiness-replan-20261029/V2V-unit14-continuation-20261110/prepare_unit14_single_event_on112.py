"""Prepare unit 14's one-event observer from the unit 5 diagnostic and sealed production."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110")
FAILURE = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
SOURCE_TASK = "7252c38f91b240858e9fec44393c8b87"
SOURCE = ROOT / "unit14-native-production-root-unsubmitted-candidate.py"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    templates = json.load(sys.stdin)
    work = ROOT / "single-event-diagnostic-20261112"
    work.mkdir()
    parent = SOURCE.read_bytes()
    parent_sha = digest(parent)
    assert parent_sha == json.loads((ROOT / "unit14-preparation-controls.json").read_bytes())["production_SHA256"]
    for name, text in templates.items():
        assert Path(name).name == name and name.endswith(".py")
        text = text.replace("unit5-qualified-output-prefilter-bootstrap.py", SOURCE.name)
        text = text.replace("2514a096a2a7f62f3e6f8d20be787fa72ce5ef60ffd029693cd0e24833a0d03e", parent_sha)
        text = text.replace("d730774aadd849879a2f3e8244f87f2b", SOURCE_TASK).replace("unit5", "unit14")
        if name == "single_event_common.py":
            text = text.replace("grant.get('unit_index') == 5", "grant.get('unit_index') == 14")
        if name == "test_single_event_contract.py":
            text = text.replace("unit_index=5", "unit_index=14")
        if name == "run_single_event.py":
            text = text.replace("['cases'][0]", "['cases'][contract['unit']['case_index']]")
        if name == "diagnostic_entry_tail.py":
            old = "    root = Path(tempfile.mkdtemp(prefix='rbf-unit14-single-transaction-'))"
            assert old in text
            text = text.replace(old, """    original.validate_execution_selection(PLAN)
    native_base = Path('/clearml_agent_cache')
    require(native_base.is_dir() and not any(p.is_symlink() for p in (native_base, *native_base.parents)), 'native base differs')
    mountinfo = Path('/proc/self/mountinfo').read_text()
    mount = original.require_native_production_mount(native_base, mountinfo)
    root = Path(tempfile.mkdtemp(prefix='rbf-unit14-single-transaction-', dir=str(native_base)))
    require(original.require_native_production_mount(root, mountinfo) == mount, 'diagnostic mount differs')""")
        (work / name).write_text(text)
    sys.path.insert(0, str(work))
    from single_event_common import canonical, database_head, record, relative_file, selected_event, verify

    tree = ast.parse(parent)
    plan = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(k, ast.Name) and k.id == "PLAN" for k in n.targets))
    assert plan["unit_index"] == 14
    unit = json.loads(plan["continuation_files"]["execution-units.json"]["text"])["units"][14]
    assert (unit["events"], unit["expected_original_factor_rows"], unit["case_index"]) == (310, 39484, 1)
    item = next(x for x in plan["items"] if x["name"] == "seed1337")
    archive = FAILURE / item["filename"]
    verify(archive, item)
    inputs = work / "verified-inputs"
    inputs.mkdir()
    members = {}
    seen = set()
    with tarfile.open(archive) as tar:
        for member in tar:
            assert member.name not in seen and (member.isfile() or member.isdir())
            seen.add(member.name)
            path = relative_file(inputs, member.name)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as origin, path.open("xb") as output:
                    shutil.copyfileobj(origin, output)
                assert path.stat().st_size == member.size
                members[member.name] = record(path)
    case = json.loads((inputs / "deployment-plan.json").read_bytes())["cases"][unit["case_index"]]
    lines = (inputs / case["schedule"]).read_bytes().splitlines(keepends=True)
    events, event = selected_event(lines, unit, 272)
    previous = events[unit["event_indices"][271]]
    event_sha = digest(lines[unit["event_indices"][272]])
    binding = json.loads((FAILURE / "failed-event-original-binding.json").read_bytes())
    assert event_sha == binding["next_event_source_line_SHA256"]
    database = FAILURE / "committed.sqlite"
    db_pin = record(database)
    assert db_pin["sha256"] == "80a648fc8b1e09d54e2f6eeb9919db827dd0e046b886981139ef0c0b9b6486eb"
    head = database_head(database)
    assert (head["committed_events"], head["last_ordinal"], head["last_event_id"]) == (272, 271, previous["event_id"])
    config = json.loads((inputs / case["configuration"]).read_bytes())
    assert head["meta"]["config"] == dict(config["limits"], state=config["state"])
    manifest_path = FAILURE / "actual-production-runtime-manifest"
    manifest_pin = record(manifest_path)
    assert manifest_pin["sha256"] == "dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57"
    manifest = json.loads(manifest_path.read_bytes())
    nominal = []
    for row in plan["nominal_original_path_assets"]:
        data = base64.b64decode(row["base64"], validate=True)
        assert len(data) == row["bytes"] and digest(data) == row["sha256"]
        nominal.append({k: row[k] for k in ("path", "bytes", "sha256")})
    failed = record(FAILURE / "failed-partial-unit")
    assert failed == dict(bytes=440450508, sha256="74ae626a5dd68360be08b2a3527bb7f6fe654d46b9afa0e8d832ea0684c54828")
    contract = dict(
        kind="V2V_unit14_single_failed_transaction_diagnostic_v1", source_task=SOURCE_TASK,
        unit_index=14, event_ordinal=272, maximum_event_calls=1, device=plan["execution_device"],
        unit=unit, original_case=case, event=event, previous_event=previous,
        event_original_line_sha256=event_sha, original_database=db_pin, original_database_head=head,
        input_members=members, actual_runtime_manifest=manifest_pin, runtime_sources=manifest["sources"],
        original_bootstrap=record(SOURCE), nominal_assets=nominal, input_packages=plan["items"],
        dependency_pins=plan["dependency_pins"],
        container_image="gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb",
        python_major_minor=[3, 12], torch_version="2.6.0+cu124", cuda_version="12.4",
        original_environment=dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                  NVIDIA_TF32_OVERRIDE="0", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0"),
        failed_archive=dict(**failed, task=SOURCE_TASK, artifact="failed-partial-unit",
                            member="complete-unit-0014/replay/sequence-0.sqlite"),
        preserve_original_budget=True, semantic_atol=1e-8, semantic_rtol=1e-8,
        factor_tolerance=1e-4, full_sequence_retry=False, numerical_acceptance=False, automatic_retry=False,
    )
    (work / "single-event-contract.json").write_bytes(canonical(contract) + b"\n")
    (work / "single-event-input-readback.json").write_bytes(canonical(dict(
        local_paths=dict(inputs=str(inputs)), input_members_verified=len(members),
        actual_runtime_source_pins=len(manifest["sources"]), original_database=db_pin,
    )))
    for name in ("build_single_event_entry.py", "prepare_single_event_release.py"):
        subprocess.run([sys.executable, "-B", str(work / name)], check=True)


if __name__ == "__main__":
    main()
