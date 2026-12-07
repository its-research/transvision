"""Terminal full46 transport collector for the exact optimized replacement.

Uses frozen original coverage/archive validators; additionally binds the deployed
optimization and independent paired gate. No numerical recomputation on Mac.
"""
import argparse,hashlib,importlib.util,json,re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FROZEN=ROOT.parent.parent/'teacher-authorized-restart-20261011/four-A100-compact-20261020/collect_sequences.py'
FROZEN_SHA='09818a7cb8a0408a9b1b27bb3b9b1bff464ee66a6f7aa50137d150a463c363be'
assert hashlib.sha256(FROZEN.read_bytes()).hexdigest()==FROZEN_SHA
spec=importlib.util.spec_from_file_location('frozen_teacher_sequence_collection',FROZEN)
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
sha,registry,download,validate_index,storage_inventory,verify_archive=(getattr(frozen,n) for n in ['sha','registry','download','validate_index','storage_inventory','verify_archive'])
TASK='75f081a82a3a4d4eb115437c2e27e69c'
def validate_combined_source(source,plan,gate):
 assert gate['task_id']==TASK and gate['registered_Linux_reports_and_output_provenance_verified'] is True
 assert gate['events']==8 and gate['full46_teacher_accepted'] is False and gate['priority_training_admitted'] is False
 spec=plan['combined_storage_gate'];record=source['combined_storage_optimization']
 assert record['source_binding_sha256']==spec['source_binding_sha256']
 assert record['changed_sources']==spec['changed_sources']
 assert record['original_runtime_bootstrap_sha256']==spec['original_runtime_bootstrap_sha256']
 result=record['gate'];assert result['paired_prefix_passed'] is True and result['full46_teacher_accepted'] is False
 assert result['source_binding_sha256']==spec['source_binding_sha256']
 for field,name in [('paired_parity_sha256','paired-parity.json'),('independent_targets_sha256','independent-targets.json')]:
  assert result[field]==gate['members']['combined-storage-admission/'+name]['sha256']
 return True

def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    assert output.is_relative_to(Path("/Volumes/Data/test/recover-before-fuse"))
    assert not any(p.is_symlink() for p in (output, *output.parents))
    submission = json.loads((ROOT / "replacement-submission.json").read_text())
    task_id, plan = submission["task_id"], submission["plan"]
    assert task_id==TASK
    gate=json.loads((ROOT/"paired-gate-registered-readback.json").read_text())
    assert plan==json.loads((ROOT/"replacement-plan-candidate.json").read_text())
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task = Task.get_task(task_id=task_id)
    if str(task.status) != "completed":
        raise RuntimeError("Full teacher collection requires a completed producer; preserve partial outputs separately")
    artifacts = registry(task)
    required = {"receipt", "exclusive-source-manifest", "replay-rank-admission"}
    if not required.issubset(artifacts):
        raise RuntimeError("Completed teacher is missing required registered final artifacts")
    assert artifacts["replay-rank-admission"]["hash"]==gate["archive_sha256"] and artifacts["replay-rank-admission"]["content_size"]==gate["archive_bytes"]
    gate_archive=Path("/Volumes/Data/test/recover-before-fuse/teacher3407-authorized-replacement-20261021/optimized-paired-gate/gate.tar.gz")
    assert gate_archive.stat().st_size==gate["archive_bytes"] and sha(gate_archive)==gate["archive_sha256"]
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == plan["bootstrap_sha256"]
    output.mkdir(exist_ok=False)
    (output / "paired-gate-registered-readback.json").write_bytes((ROOT / "paired-gate-registered-readback.json").read_bytes())
    (output / "manifest.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        download(http, artifacts["receipt"], output / "receipt")
        receipt = json.loads((output / "receipt").read_text())
        download(http, artifacts["exclusive-source-manifest"], output / "exclusive-source-manifest")
        source = json.loads((output / "exclusive-source-manifest").read_text())
        assert source["bootstrap_sha256"] == plan["bootstrap_sha256"]
        assert source["patches"] == plan["exclusive_patches"]
        assert source["source_replacements"] == plan["source_replacements"]
        assert source["configuration"] == plan["configuration"]
        assert source["original_source"] == plan["source"]
        validate_combined_source(source,plan,gate)
        spec = plan["events"]
        parent = Task.get_task(task_id=spec["task"])
        assert str(parent.status) == "completed"
        artifact = parent.artifacts[spec["key"]]
        assert artifact.hash == spec["sha256"] and artifact.size == spec["bytes"]
        download(http, {"uri": artifact.url, "hash": artifact.hash, "content_size": artifact.size}, output / "events.json")
        events = json.loads((output / "events.json").read_text())
        records, readbacks = {}, {}
        assert len(receipt["sequence_storage"]) == 46
        for record in receipt["sequence_storage"]:
            key = record["artifact"]
            assert re.fullmatch(r"replay-rank[0-3]-sequence[0-9]+", key) and key not in records
            for suffix, target in (("-storage", records), ("-byte-readback", readbacks)):
                name = key + suffix
                download(http, artifacts[name], output / name)
                target[key] = json.loads((output / name).read_text())
        indexes = validate_index(receipt, plan, task_id, events, artifacts, records, readbacks)
        (output / "sequence-storage-inventory.json").write_text(
            json.dumps(storage_inventory(indexes), indent=2) + "\n")
        needed = sum(r["archive_bytes"] for r in indexes)
        assert shutil.disk_usage(output).free > needed
        result = {"task_id": task_id, "sequences": [], "full_transport_readback": False,
                  "scientific_acceptance": False, "frozen_coverage_collector_sha256": FROZEN_SHA, "combined_source_and_paired_gate_bound": True}
        for record in indexes:
            path = output / record["artifact"]
            download(http, artifacts[record["artifact"]], path)
            result["sequences"].append(verify_archive(path, record))
            (output / "collection.json").write_text(json.dumps(result, indent=2) + "\n")
    task.reload()
    if str(task.status) != "completed":
        raise RuntimeError("Producer status changed during collection; full readback remains unaccepted")
    assert registry(task) == artifacts
    result["full_transport_readback"] = True
    (output / "collection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"task_id": task_id, "sequences": 46, "full_transport_readback": True,
                      "scientific_acceptance": False, "frozen_coverage_collector_sha256": FROZEN_SHA, "combined_source_and_paired_gate_bound": True}))


if __name__ == "__main__":
    main()
