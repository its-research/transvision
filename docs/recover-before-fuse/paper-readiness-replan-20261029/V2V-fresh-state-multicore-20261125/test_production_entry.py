"""Synthetic metadata-only tests; no database or numerical replay is opened."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("cpu4_production_gate_under_test", HERE / "production_entry.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def receipt(inspector_sha="1" * 64):
    result = copy.deepcopy(gate.CONTROL_RESULT)
    coverage = dict(sequence=result["sequence"], states=result["states"], events=result["events"],
                    predictions=result["predictions"], states_by_rank=[100000, 100000, 100000, 40873],
                    events_by_rank=[37, 37, 37, 36], predictions_by_rank=[4386] * 4, component_count=10)
    shards = []
    for rank in range(4):
        shard_result = dict(result)
        for field in ("states", "events", "predictions"):
            shard_result[field] = coverage[field + "_by_rank"][rank]
        shards.append(dict(rank=rank, workers=4, shard_only=True, pid=100 + rank, result=shard_result,
                           oracle_sha256=gate.FROZEN_ORACLE_SHA, numpy_version="1.26.4",
                           blas_inspector_module="runtime_readonly", blas_inspector_sha256=inspector_sha,
                           thread_environment={name: "1" for name in gate.THREAD_VARS},
                           BLAS=[dict(sha256="2" * 64, RTLD_NOLOAD=True,
                                      interfaces=[dict(symbol="openblas_get_num_threads64_", threads=1)])]))
    execution = dict(kind="V2V_fresh_state_multicore_execution_candidate_v1", workers=4, workers_used=4,
                     per_process_blas_threads=1, rank_coverage_complete=True, per_process_blas_threads_verified=True,
                     original_oracle_file_modified=False, source_sha256=gate.SOURCES["parallel_fresh_state.py"],
                     oracle_sha256=gate.FROZEN_ORACLE_SHA, database_sha256=result["database_sha256"],
                     start_method="spawn", selector="state_handle_mod_and_event_ordinal_mod",
                     blas_inspector_module="runtime_readonly", process_ids=[100, 101, 102, 103],
                     independent_row_coverage=coverage, shards=shards)
    return dict(kind="V2V_CPU4_frozen_oracle_full_unit0_qualification_v1",
                complete_unit0_parallel_control_passed=True, frozen_numeric_oracle_sha256=gate.FROZEN_ORACLE_SHA,
                parallel_sources=dict(gate.SOURCES), historical_reference_result=dict(gate.CONTROL_RESULT),
                worker="10.100.34.130-5090:gpu0,1,2,3", existing_tasks_modified=False,
                production_coverage_changed=False, result=result, parallel_execution=execution)


class QualificationGateTest(unittest.TestCase):
    def test_complete_synthetic_control(self):
        self.assertTrue(gate.validate_control(receipt(), "1" * 64))

    def test_incomplete_or_changed_evidence_rejected(self):
        cases = {
            "old_serial_kind": lambda p: p.update(kind="historical_serial_qualification"),
            "missing_control_pass": lambda p: p.pop("complete_unit0_parallel_control_passed"),
            "engine_source": lambda p: p["parallel_sources"].update({"parallel_fresh_state.py": "f" * 64}),
            "original_result_count": lambda p: p["result"].update(states=340872),
            "reused_pid": lambda p: p["parallel_execution"]["shards"][3].update(pid=100),
            "duplicate_rank": lambda p: p["parallel_execution"]["shards"][3].update(rank=0),
            "blas_threads": lambda p: p["parallel_execution"]["shards"][0]["BLAS"][0]["interfaces"][0].update(threads=2),
            "blas_binary": lambda p: p["parallel_execution"]["shards"][0]["BLAS"][0].update(sha256="3" * 64),
            "inspector_source": lambda p: p["parallel_execution"]["shards"][0].update(blas_inspector_sha256="4" * 64),
            "rank_coverage": lambda p: p["parallel_execution"]["independent_row_coverage"]["states_by_rank"].__setitem__(0, 99999),
            "nonfinite_error": lambda p: p["result"].update(max_abs_error=float("nan")),
            "scope_change": lambda p: p.update(production_coverage_changed=True),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                proof = receipt()
                mutate(proof)
                with self.assertRaises(ValueError):
                    gate.validate_control(proof, "1" * 64)

    def test_production_requires_frozen_result_flags_and_control_blas(self):
        proof = receipt()
        signature = gate.validate_control(proof, "1" * 64)
        proof["result"]["stored_states_and_chosen_outputs_checked"] = False
        for shard in proof["parallel_execution"]["shards"]:
            shard["result"]["stored_states_and_chosen_outputs_checked"] = False
        with self.assertRaises(ValueError):
            gate.validate_execution(proof["parallel_execution"], proof["result"], "1" * 64, signature)
        proof = receipt()
        for shard in proof["parallel_execution"]["shards"]:
            shard["BLAS"][0]["sha256"] = "3" * 64
        with self.assertRaises(ValueError):
            gate.validate_execution(proof["parallel_execution"], proof["result"], "1" * 64, signature)

    def test_explicit_provenance_source_and_environment_gates(self):
        with tempfile.TemporaryDirectory(prefix="v2v_cpu4_metadata_test_") as temp:
            root = Path(temp)
            for name in (*gate.SOURCES, "production_entry.py"):
                (root / name).write_bytes((HERE / name).read_bytes())
            for name in ("runtime_readonly.py", "qualified_query_cache_linux_entry.py"):
                (root / name).write_text("# synthetic metadata fixture only\n")
            proof_path = root / "proof.json"
            proof_path.write_text(json.dumps(receipt(gate.sha(root / "runtime_readonly.py"))))
            route_path = root / "route.json"
            pins = {p.name: gate.sha(p) for p in root.glob("*.py")}
            route_path.write_text(json.dumps(dict(adapter_sources=pins)))
            args = argparse.Namespace(unit=41, parallel_qualification_task=gate.CONTROL_TASK,
                                      parallel_qualification=proof_path,
                                      parallel_qualification_sha256=gate.sha(proof_path), route=route_path,
                                      route_sha256=gate.sha(route_path), database_sha256="f" * 64)
            env = {name: "1" for name in gate.THREAD_VARS}
            env.update(V2V_FRESH_STATE_PROCESSES="4", CUDA_VISIBLE_DEVICES="")
            with patch.object(gate, "ROOT", root), patch.dict(os.environ, env):
                signature, reference = gate.load_gate(args)
                self.assertTrue(signature)
                self.assertEqual(reference["task"], gate.CONTROL_TASK)
                for field, bad in (("unit", 0), ("unit", 53), ("parallel_qualification_task", "other-task"),
                                   ("parallel_qualification_sha256", "0" * 64),
                                   ("database_sha256", gate.CONTROL_RESULT["database_sha256"])):
                    with self.subTest(field=field, value=bad):
                        changed = copy.copy(args)
                        setattr(changed, field, bad)
                        with self.assertRaises(ValueError):
                            gate.load_gate(changed)
                with patch.dict(os.environ, {"V2V_FRESH_STATE_PROCESSES": "3"}):
                    with self.assertRaises(ValueError):
                        gate.load_gate(args)
                del pins["production_entry.py"]
                route_path.write_text(json.dumps(dict(adapter_sources=pins)))
                args.route_sha256 = gate.sha(route_path)
                with self.assertRaises(ValueError):
                    gate.load_gate(args)


if __name__ == "__main__":
    unittest.main()
