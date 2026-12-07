"""Prepare the user-selected four-A100 storage variant, without dispatch."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "two-card-20261020"


def assignment(source, name):
    return next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def function(source, name):
    return next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                and n.name == name)


def main():
    assert not (ROOT / "submission.json").exists(), "submitted candidate is frozen; create a new version for further changes"
    original = (ROOT.parent / "teacher-original-producer-readback-20261020.py").read_text()
    assert hashlib.sha256(original.encode()).hexdigest() == (
        "c847e3bef79402d7f8cf755530091f3a25601e07e7295c910f8aaefab8c01359")
    compact = (PRIOR / "teacher3407-two-card-compact-candidate.py").read_text()
    assert hashlib.sha256(compact.encode()).hexdigest() == (
        "973fe07f9fff5499e16ae59d9bc0a603424165cb4c37f71f20d749b9ace6f16f")
    patches = ast.literal_eval(assignment(compact, "PATCHES").value)
    codec_path = "transvision/models/event_track_v2x/compact_witness_storage.py"
    codec = (ROOT.parents[3] / codec_path).read_bytes()
    ast.parse(codec)
    patches[codec_path] = {
        "sha256": hashlib.sha256(codec).hexdigest(),
        "data": base64.b64encode(zlib.compress(codec)).decode(),
    }
    node = assignment(original, "PATCHES")
    lines = original.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = ["PATCHES=" + repr(patches) + "\n"]
    source = "".join(lines)
    device = ast.get_source_segment(compact, function(compact, "select_admitted_devices"))
    device = device.replace("len(selected)==2 and len(set(selected))==2",
                            "len(selected)==4 and len(set(selected))==4")
    helper = (PRIOR / "verified_archive_upload.py").read_text()
    source = source.replace("def main():\n", device + "\n\n" + helper + "\ndef main():\n", 1)
    source = source.replace("def main():\n import torch\n", "def main():\n", 1)
    old = ";assert plan['world_size'] in (4,8) and torch.cuda.device_count()==plan['world_size']"
    new = """
 assert plan['seed']==3407 and plan['world_size']==4 and plan['physical_gpu_count']==4
 assert plan['hardware']=='A100' and plan['resource_admission_mode']=='observe_before_and_after_input_preparation'
 assert plan['teacher_witness_storage']=='canonical_json_shared_list_chunks_v2'
 assert plan['compact_storage_software_controls_passed'] is True
 select_admitted_devices(plan)
 import torch
 assert torch.cuda.device_count()==4
 assert all('A100' in torch.cuda.get_device_name(i) for i in range(4))
 assert all(torch.cuda.get_device_capability(i)==(8,0) for i in range(4))
 assert 'sm_80' in torch.cuda.get_arch_list()
"""
    assert source.count(old) == 1
    source = source.replace(old, new.rstrip())
    old_upload = "   task.upload_artifact(f'replay-rank{rank}',artifact_object=archive,wait_on_upload=True)"
    assert source.count(old_upload) == 1
    source = source.replace(old_upload, "   upload_verified_archive(task,f'replay-rank{rank}',archive)")
    ast.parse(source)
    for name in ("work", "teacher_admission"):
        assert ast.dump(function(source, name)) == ast.dump(function(original, name))
    spawn = "torch.multiprocessing.spawn(work,args=(str(base),plan),nprocs=plan['world_size'],join=True)"
    assert source.count(spawn) == original.count(spawn) == 1
    output = ROOT / "teacher3407-four-A100-compact-candidate.py"
    # Preserve the validated cumulative-layout candidate as an explicit parent.
    cumulative = ROOT / "teacher3407-four-A100-compact-cumulative.py"
    if not cumulative.exists():
        cumulative.write_text(source)
    storage_helper = (ROOT / "sequence_storage.py").read_text() + "\n" + (ROOT / "runtime_admission.py").read_text()
    source = source.replace("def main():\n", storage_helper + "\ndef main():\n", 1)
    original_work = ast.get_source_segment(source, function(source, "work"))
    changed_work = original_work + """
   if receipt is not None:
    preserve_completed_sequence(Task.get_task(task_id=plan['storage_task_id']),base,rank,sequence,destination)
"""
    source = source.replace(original_work, changed_work, 1)
    current_work = function(source, "work")
    # Removing the sole post-completion transport statement restores all
    # original scientific work, including iteration, budgets and factor checks.
    loop = next(n for n in ast.walk(current_work) if isinstance(n, ast.For)
                and isinstance(n.target, ast.Name) and n.target.id == "sequence")
    transport = loop.body.pop()
    assert isinstance(transport, ast.If)
    assert "preserve_completed_sequence" in ast.unparse(transport)
    assert ast.dump(current_work) == ast.dump(function(original, "work"))
    source = source.replace(
        "  " + spawn,
        "  observe_storage_runtime(task,base,plan,'inputs-verified')\n  plan=dict(plan,storage_task_id=task.id)\n  " + spawn, 1)
    source = source.replace("  teacher_admission(plan,base)",
                            "  observe_storage_runtime(task,base,plan,'before-inputs')\n  teacher_admission(plan,base)", 1)
    needle = "receipt={'kind':'rbf_final_refit_capacity_witness_full_train_teacher_candidate_v1'"
    assert source.count(needle) == 1
    source = source.replace(needle, "sequence_storage=[json.loads(q.read_text()) for q in sorted(base.glob('replay-rank*-sequence*-storage.json'))]\n complete=complete and len(sequence_storage)==46 and len({r['sequence_id'] for r in sequence_storage})==46\n receipt={'output_layout':'per_sequence_remote_verified_v1','sequence_storage':sequence_storage,'kind':'rbf_final_refit_capacity_witness_full_train_teacher_candidate_v1'", 1)
    source = source.replace(
        "  if (base/f'rank-{rank}').exists():",
        "  if (base/f'rank-{rank}').exists() and any(q.is_file() for q in (base/f'rank-{rank}').rglob('*')):", 1)
    ast.parse(source)
    output.write_text(source)
    original_plan = json.loads((PRIOR / "original-plan-readback.json").read_text())
    plan = dict(original_plan)
    plan.update(
        bootstrap_sha256=hashlib.sha256(source.encode()).hexdigest(),
        exclusive_patches={k: v["sha256"] for k, v in patches.items()},
        physical_gpu_count=4, hardware="A100", admitted_GPU_UUIDs=[],
        resource_admission_mode="observe_before_and_after_input_preparation",
        compact_storage_software_controls_passed=False,
        teacher_witness_storage="canonical_json_shared_list_chunks_v2",
        output_storage_layout="per_sequence_remote_verified_v1",
        storage_capacity_admission={
            "historical_four_sequence_plus_archive_bytes": 227250883255,
            "available_headroom_multiplier": 2,
            "required_free_bytes_after_input_preparation": 454501766510,
            "basis": "All original seed1337 files, four original-stride rank maxima plus one raw-sized archive; no compact compression credit",
            "scope": "Empirical admission envelope with 2x available headroom; not a proven seed3407 bound or an output/workload cap",
            "failed_local_outputs_preserved": True,
        },
    )
    (ROOT / "plan-candidate.json").write_text(json.dumps(plan, indent=2) + "\n")
    changed = [k for k in original_plan if original_plan[k] != plan[k]]
    assert sorted(changed) == ["bootstrap_sha256", "exclusive_patches"]
    report = {
        "authority": ["存储优化后的版本在A100上进行", "四卡"],
        "source_sha256": plan["bootstrap_sha256"],
        "physical_GPU_count": 4, "logical_rank_count": 4,
        "scheduler": "original multiprocessing.spawn; four ranks concurrently",
        "CUDA_enabled": True,
        "original_scientific_work_AST_identical_after_removing_one_transport_call": True,
        "original_teacher_admission_AST_identical": True,
        "output_storage_layout": "per_sequence_remote_verified_v1",
        "local_retention": "successful-run path: four current sequence directories plus one serial archive; completed sequences released only after full remote byte verification; failed sequence directories remain",
        "changed_original_plan_fields": changed,
        "storage_patch_hashes": plan["exclusive_patches"],
        "prior_storage_validation": str(PRIOR / "frozen-compact-storage-check.json"),
        "remaining": [
            "qualify per-sequence storage index and independent collection",
            "qualify teacher3407 peak storage against shared-host availability",
            "fresh physical UUID admission and complete input byte readback in selected runtime",
        ],
        "dispatch_ready": False, "teacher_dispatched": False,
        "scientific_acceptance": False,
    }
    (ROOT / "build-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
