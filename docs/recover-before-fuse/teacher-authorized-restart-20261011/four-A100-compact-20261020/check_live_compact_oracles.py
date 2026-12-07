"""Check actual embedded live-writer outputs against independent v2 readers."""
import ast
import base64
import copy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import zlib

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools/event_track_v2x"))
from compact_teacher_live_oracle_adapter import bind_compact_sqlite, file_sha
from build_storage_oracles import FROZEN, PINS


def load(path, digest, name):
    assert file_sha(path) == digest
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    source = ROOT / "teacher3407-four-A100-compact-candidate.py"
    tree = ast.parse(source.read_text())
    patches = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                  and any(isinstance(t, ast.Name) and t.id == "PATCHES" for t in n.targets)))
    loaded = {}
    package = importlib.import_module("transvision.models.event_track_v2x")
    for leaf in ("residual_frontier", "exclusive_completion_tracking",
                 "exclusive_teacher_probe_witness", "compact_witness_storage",
                 "compact_teacher_probe_witness"):
        name = "transvision.models.event_track_v2x." + leaf
        spec = patches["transvision/models/event_track_v2x/" + leaf + ".py"]
        raw = zlib.decompress(base64.b64decode(spec["data"]))
        assert hashlib.sha256(raw).hexdigest() == spec["sha256"]
        module = types.ModuleType(name)
        module.__package__ = package.__name__
        module.__file__ = str(REPO / "transvision/models/event_track_v2x" / (leaf + ".py"))
        sys.modules[name] = module
        setattr(package, leaf, module)
        exec(compile(raw, module.__file__, "exec"), module.__dict__)
        loaded[leaf] = spec["sha256"]

    from transvision.models.event_track_v2x.exclusive_teacher_probe_witness import ExclusiveWitnessTeacher
    from transvision.models.event_track_v2x.compact_teacher_probe_witness import CompactWitnessTeacher
    from transvision.models.event_track_v2x.exclusive_completion_tracking import PersistentExclusiveCompletionConfig
    from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection, PaperForestTrackingConfig
    from transvision.models.event_track_v2x.identity_forest import IdentityNode

    old = load(FROZEN / "trajectory.py", PINS["trajectory.py"], "old_trajectory")
    pins = json.loads((ROOT / "independent-storage-oracle-build.json").read_text())["modules"]
    new_path = ROOT / "independent-storage-v2/trajectory.py"
    new_sha = pins["trajectory.py"]["sha256"]
    new = load(new_path, new_sha, "compact_trajectory")
    matrix_path = Path("/Volumes/Data/test/recover-before-fuse/artifacts/"
                       "rbf-exclusive-frontier-CPU-interface-v1-20261002/interface-matrix.json")
    assert file_sha(matrix_path) == "0662e77b541fcfd88fefa9d7df3266d69f555468e1c824251505dbdff5f1484a"
    matrix = json.loads(matrix_path.read_bytes())
    rows_out = []
    for regime, width, budget in [("late", 1, 4), ("late", 4, 16), ("conflicts", 1, 1),
                                  ("conflicts", 4, 4), ("extreme", 1, 16), ("disconnected", 4, 4)]:
        base = next(c for c in matrix["cases"] if c["variant"] == "bound" and c["seed"] == 1337
                    and c["regime"] == regime and c["width"] == width and c["budget"] == budget)
        detections = tuple(RawIdentityDetection(**dict(v, node=IdentityNode(**v["node"]))) for v in base["raw"])
        rows = tuple(tuple((p, float(w)) for p, w in r) for r in base["rows"])
        cfg = copy.deepcopy(base["configuration"])
        state = cfg.pop("state")
        config = PersistentExclusiveCompletionConfig(state=PaperForestTrackingConfig(**state), **cfg)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp).resolve() / name for name in ("legacy.sqlite", "compact.sqlite")]
            writers = [ExclusiveWitnessTeacher(paths[0], sequence_id="fixture", config=config),
                       CompactWitnessTeacher(paths[1], sequence_id="fixture", config=config)]
            try:
                for ordinal, (lo, hi, clock) in enumerate(
                        ((0, 2, 1100000), (2, 4, 1300000), (4, 5, 1500000), (5, 5, 1700000))):
                    outputs = [w.step(detections[lo:hi], rows[lo:hi], frame_id=str(ordinal),
                                      event_id=str(ordinal), reference_us=clock, decision_us=clock)
                               for w in writers]
                    assert outputs[0].prediction_json == outputs[1].prediction_json
                    assert outputs[0].audit["allocation_trace"] == outputs[1].audit["allocation_trace"]
            finally:
                for writer in writers:
                    writer.close()
            raw_result = old.verify_database(paths[0], file_sha(paths[0]))
            raw_numeric = old.numeric.verify_database(paths[0], file_sha(paths[0]))
            compact_sha = file_sha(paths[1])
            with bind_compact_sqlite(paths[1], compact_sha,
                                    [(new, new_sha), (new.numeric, pins["oracle.py"]["sha256"])]) as adapter:
                compact_result = new.verify_database(paths[1], compact_sha)
                compact_numeric = new.numeric.verify_database(paths[1], compact_sha)
                assert adapter.open_count == 2
            # No metadata normalization: each oracle rejects the other's version.
            with bind_compact_sqlite(paths[1], compact_sha, [(old, PINS["trajectory.py"])]):
                try:
                    old.verify_database(paths[1], compact_sha)
                except AssertionError:
                    pass
                else:
                    raise AssertionError("legacy oracle accepted compact schema")
            try:
                new.verify_database(paths[0], file_sha(paths[0]))
            except AssertionError:
                pass
            else:
                raise AssertionError("compact oracle accepted legacy schema")
            assert file_sha(paths[1]) == compact_sha
            for result in (raw_result, compact_result, raw_numeric, compact_numeric):
                for field in ("database_sha256", "elapsed_seconds", "kind"):
                    result.pop(field)
            assert raw_result == compact_result
            assert raw_numeric == compact_numeric
            assert compact_result["atol"] == compact_result["rtol"] == 1e-8
            assert compact_numeric["atol"] == compact_numeric["rtol"] == 1e-8
            # A newly supplied physical digest cannot hide a corrupt chunk.
            db = sqlite3.connect(paths[1])
            db.execute("UPDATE priority_witness_chunks SET payload=x'00'")
            db.commit()
            db.close()
            with bind_compact_sqlite(paths[1], file_sha(paths[1]), [(new, new_sha)]):
                try:
                    new.verify_database(paths[1], file_sha(paths[1]))
                except sqlite3.OperationalError:
                    pass
                else:
                    raise AssertionError("corrupt live compact chunks accepted")
            rows_out.append({"regime": regime, "width": width, "budget": budget,
                             "independent_results_equal": True, "cross_schema_rejected": True,
                             "corruption_rejected": True, "result": compact_result,
                             "numeric_result": compact_numeric})
    report = {"producer_sha256": file_sha(source), "embedded_modules": loaded,
              "oracle_modules": pins, "cases": rows_out, "passed": True,
              "live_reader_sha256": file_sha(REPO / "tools/event_track_v2x/compact_teacher_live_reader.py"),
              "live_adapter_sha256": file_sha(REPO / "tools/event_track_v2x/compact_teacher_live_oracle_adapter.py"),
              "scope": "Six finite live-writer controls; not complete teacher3407 train targets or CUDA qualification",
              "scientific_acceptance": False}
    (ROOT / "live-compact-oracle-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": True, "cases": len(rows_out), "scientific_acceptance": False}))


if __name__ == "__main__":
    main()
