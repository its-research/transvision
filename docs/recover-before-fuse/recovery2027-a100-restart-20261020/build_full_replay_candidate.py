"""Build a local candidate only. Never submit or overwrite an existing build."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib
import zipfile

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "recovery2027-threaded-optimization-20261019"
PACKAGE_SHA = "3e2c8cabe3fa39b3c0c9686698b93b808d5417da2e4467d60af6978f115a32b0"
BOOTSTRAP_SHA = "2970c568fe6528c2981c1fbb65e438c75cc5403c141069730a39735dabf6528d"
NAMES = [
    "incremental_projection_candidate.py",
    "prepared_threaded_factors_candidate.py",
    "prepared_threaded_factors_v2_candidate.py",
    "indexed_observation_slots_candidate.py",
    "threaded_factors.py",
    "restricted_children.cpp",
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build():
    package = (HERE / "reference-112-v2-inputs.zip").read_bytes()
    assert sha(package) == PACKAGE_SHA
    original = (OLD / "four-GPU-restart-candidate-bootstrap.py").read_bytes()
    assert sha(original) == BOOTSTRAP_SHA
    source = original.decode()
    with zipfile.ZipFile(HERE / "reference-112-v2-inputs.zip") as archive:
        files = {name: archive.read(name) for name in NAMES}
        for name in ("recovery_off_tracking.py", "threaded_action_adapter.py"):
            files[name] = archive.read(
                "runtime/transvision/models/event_track_v2x/" + name
            )
    embedded = {
        name: {"sha256": sha(data),
               "data": base64.b64encode(zlib.compress(data)).decode()}
        for name, data in files.items()
    }
    tree = ast.parse(source)
    assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "OPTIMIZATION"
                for target in node.targets)
    )
    lines = source.splitlines(keepends=True)
    lines[assignment.lineno - 1:assignment.end_lineno] = [
        "OPTIMIZATION=" + repr(embedded) + "\n"
    ]
    source = "".join(lines)
    anchor = "assert isinstance(threads,list) and len(threads)==4 and all(type(n) is int and 1<=n<=64 for n in threads)"
    assert source.count(anchor) == 1
    source = source.replace(anchor, "assert threads == [8,8,8,8]")
    anchor = "base=Path(base_raw);packages(base/'source');torch.set_num_threads(1);"
    assert source.count(anchor) == 1
    replacement = """base=Path(base_raw);packages(base/'source')
 sys.path.insert(0,str(base/'source/transvision/models/event_track_v2x'))
 from incremental_projection_candidate import projected_kernel_choice
 from transvision.models.event_track_v2x.recovery_off_tracking import HistoryRestriction
 HistoryRestriction.kernel_choice=projected_kernel_choice
 from prepared_threaded_factors_v2_candidate import PreparedThreadedFactors
 from transvision.models.event_track_v2x import threaded_action_adapter
 threaded_action_adapter.wrap_action_factors=lambda factors:PreparedThreadedFactors(factors,str(base/'threaded-restricted-children.so'),8)
 from indexed_observation_slots_candidate import install
 from transvision.models.event_track_v2x.persistent_component_store import _Namespace
 install(_Namespace)
 torch.set_num_threads(1);"""
    source = source.replace(anchor, replacement)
    compile(source, "full-replay-bootstrap.py", "exec")
    plan = json.loads((OLD / "four-GPU-restart-candidate-plan.json").read_text())
    plan["threaded_optimization"]["source_sha256"] = {
        name: value["sha256"] for name, value in embedded.items()
    }
    plan["threaded_optimization"]["threads_per_rank"] = [8] * 4
    # Physical allocation remains unresolved until fresh resource admission.
    plan["threaded_optimization"]["expected_GPU_UUIDs"] = None
    plan["bootstrap_sha256"] = sha(source.encode())
    destination = HERE / "full-replay-candidate"
    destination.mkdir(exist_ok=False)
    (destination / "bootstrap.py").write_text(source)
    (destination / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (destination / "build.json").write_text(json.dumps({
        "parent_bootstrap_sha256": BOOTSTRAP_SHA,
        "validated_112_package_sha256": PACKAGE_SHA,
        "bootstrap_sha256": sha(source.encode()),
        "embedded_sources": plan["threaded_optimization"]["source_sha256"],
        "local_syntax_passed": True,
        "installer_runtime_verified": False,
        "GPU_forward_integration_verified": False,
        "deployment_ready": False,
        "scientific_acceptance": False,
    }, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    build()
