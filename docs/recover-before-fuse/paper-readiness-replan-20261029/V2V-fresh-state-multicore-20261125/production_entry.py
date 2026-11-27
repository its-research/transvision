"""Require the separately registered CPU4 control before a production replay.

The frozen unit0 control uses its separately pinned entry directly. This wrapper
has no unqualified/bootstrap mode. Its caller must authenticate and read back the
registered artifact from CONTROL_TASK only after that task is completed and its
script matches CONTROL_WORKER_SHA; the artifact SHA is then an explicit argument.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys


ROOT = Path(__file__).resolve().parent
CONTROL_TASK = "f7a17ab3dc4847189c1829f815079da3"
CONTROL_WORKER_SHA = "3f436fb0d5d634ca71dd2169753ee3b2d47dfd8029d0d77d215899bcfc18f2ff"
CONTROL_ARTIFACT = "cpu4-full-unit0-qualification"
FROZEN_ORACLE_SHA = "323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865"
SOURCES = {
    "parallel_fresh_state.py": "66125a0d2aca959101433349f3059e3b08cbc85b2179283cd7568479d243e17c",
    "parallel_qualified_linux_entry.py": "367d1cfc34cd56871a5decb385dfc13681e4c36be18756dc8654b0c5fabc20e5",
}
UNITS = {5, 14, 23, 32, 41, 50, 59, 68, 77}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
CONTROL_RESULT = {
    "sequence": "testoutput_CAV_data_2022-03-15-09-54-40_0",
    "database_sha256": "439eb4dc5e38dded28512bc986d9633e9c58274af625a6889315d0e0f4b27dc4",
    "states": 340873, "events": 147, "predictions": 17544,
    "max_abs_error": 6.6631145045903395e-12,
    "atol": 1e-8, "rtol": 1e-8,
    "stored_states_and_chosen_outputs_checked": True,
    "identity_search_and_partition_bound_acceptance": False,
    "paper_performance_complete": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positive_int(value):
    return type(value) is int and value > 0


def validate_result(result, expected):
    require(isinstance(result, dict) and set(result) == set(CONTROL_RESULT), "Frozen result fields differ")
    for key, value in expected.items():
        if key == "max_abs_error":
            continue
        require(type(result[key]) is type(value) and result[key] == value, "Result differs: " + key)
    error = result["max_abs_error"]
    require(type(error) in (int, float) and math.isfinite(error) and error >= 0, "Invalid numerical error")


def blas_signature(pools):
    require(isinstance(pools, list) and bool(pools), "Actual BLAS observations are missing")
    signature = []
    for pool in pools:
        digest = pool.get("sha256")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "Invalid BLAS source SHA")
        require(pool.get("RTLD_NOLOAD") is True, "BLAS observation did not inspect an already loaded library")
        interfaces = pool.get("interfaces")
        require(isinstance(interfaces, list) and bool(interfaces), "Actual BLAS interfaces are missing")
        symbols = []
        for interface in interfaces:
            require(type(interface.get("threads")) is int and interface["threads"] == 1, "BLAS is not single-threaded")
            require(isinstance(interface.get("symbol"), str) and bool(interface["symbol"]), "Invalid BLAS interface")
            symbols.append(interface["symbol"])
        signature.append((digest, tuple(sorted(symbols))))
    return tuple(sorted(signature))


def validate_execution(execution, result, inspector_sha, expected_blas=None):
    require(isinstance(execution, dict), "Parallel execution receipt is missing")
    require(isinstance(result, dict) and set(result) == set(CONTROL_RESULT), "Frozen result fields differ")
    require(isinstance(result["sequence"], str) and bool(result["sequence"]), "Result sequence is missing")
    require(isinstance(result["database_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", result["database_sha256"]), "Result database SHA is invalid")
    for field in ("states", "events", "predictions"):
        require(type(result[field]) is int and result[field] >= 0, "Invalid result count: " + field)
    for field in ("atol", "rtol", "stored_states_and_chosen_outputs_checked",
                  "identity_search_and_partition_bound_acceptance", "paper_performance_complete"):
        require(type(result[field]) is type(CONTROL_RESULT[field]) and result[field] == CONTROL_RESULT[field],
                "Frozen result semantics differ: " + field)
    validate_result(result, result)
    require(execution.get("kind") == "V2V_fresh_state_multicore_execution_candidate_v1", "Execution kind differs")
    for key, expected in (("workers", 4), ("workers_used", 4), ("per_process_blas_threads", 1)):
        require(type(execution.get(key)) is int and execution[key] == expected, "Execution differs: " + key)
    for key in ("rank_coverage_complete", "per_process_blas_threads_verified"):
        require(execution.get(key) is True, "Execution evidence missing: " + key)
    require(execution.get("original_oracle_file_modified") is False, "Frozen oracle was modified")
    require(execution.get("source_sha256") == SOURCES["parallel_fresh_state.py"], "Parallel engine source differs")
    require(execution.get("oracle_sha256") == FROZEN_ORACLE_SHA, "Numerical oracle source differs")
    require(execution.get("database_sha256") == result["database_sha256"], "Execution database binding differs")
    require(execution.get("start_method") == "spawn", "Process start method differs")
    require(execution.get("selector") == "state_handle_mod_and_event_ordinal_mod", "Partition selector differs")
    require(execution.get("blas_inspector_module") == "runtime_readonly", "BLAS inspector module differs")
    pids = execution.get("process_ids")
    require(isinstance(pids, list) and len(pids) == 4 and all(positive_int(p) for p in pids)
            and len(set(pids)) == 4, "Four distinct process IDs are required")
    coverage = execution.get("independent_row_coverage")
    require(isinstance(coverage, dict) and coverage.get("sequence") == result["sequence"], "Coverage sequence differs")
    for field in ("states", "events", "predictions"):
        counts = coverage.get(field + "_by_rank")
        require(isinstance(counts, list) and len(counts) == 4
                and all(type(n) is int and n >= 0 for n in counts), "Invalid rank coverage: " + field)
        require(type(coverage.get(field)) is int and sum(counts) == coverage[field] == result[field],
                "Coverage total differs: " + field)
        if field != "predictions":
            require(all(counts), "Control contains an empty state/event shard")
    shards = execution.get("shards")
    require(isinstance(shards, list) and len(shards) == 4, "Four shard receipts are required")
    require(all(type(s.get("rank")) is int for s in shards)
            and sorted(s["rank"] for s in shards) == list(range(4)), "Shard ranks are incomplete or duplicated")
    require(all(positive_int(s.get("pid")) for s in shards)
            and {s["pid"] for s in shards} == set(pids), "Shard process IDs differ")
    observed_blas = None
    for shard in shards:
        require(type(shard.get("workers")) is int and shard["workers"] == 4
                and shard.get("shard_only") is True, "Shard execution identity differs")
        require(shard.get("oracle_sha256") == FROZEN_ORACLE_SHA, "Shard oracle differs")
        require(shard.get("numpy_version") == "1.26.4", "Shard NumPy version differs")
        require(shard.get("blas_inspector_module") == "runtime_readonly"
                and shard.get("blas_inspector_sha256") == inspector_sha, "Shard BLAS inspector source differs")
        require(shard.get("thread_environment") == {name: "1" for name in THREAD_VARS}, "Shard thread environment differs")
        signature = blas_signature(shard.get("BLAS"))
        if observed_blas is None:
            observed_blas = signature
        require(signature == observed_blas, "Shard BLAS binaries differ")
        if expected_blas is not None:
            require(signature == expected_blas, "Production BLAS differs from qualified control")
        expected = dict(result)
        for field in ("states", "events", "predictions"):
            expected[field] = coverage[field + "_by_rank"][shard["rank"]]
        validate_result(shard.get("result"), expected)
    require(result["max_abs_error"] == max(s["result"]["max_abs_error"] for s in shards), "Aggregate numerical error differs")
    return observed_blas


def validate_control(proof, inspector_sha):
    require(isinstance(proof, dict) and proof.get("kind") == "V2V_CPU4_frozen_oracle_full_unit0_qualification_v1", "A new CPU4 control receipt is required")
    require(proof.get("complete_unit0_parallel_control_passed") is True, "CPU4 control has not passed")
    require(proof.get("frozen_numeric_oracle_sha256") == FROZEN_ORACLE_SHA, "Control oracle differs")
    require(proof.get("parallel_sources") == SOURCES, "Control source pins differ")
    require(proof.get("historical_reference_result") == CONTROL_RESULT, "Historical full-unit0 reference differs")
    require(proof.get("worker") == "10.100.34.130-5090:gpu0,1,2,3", "Control worker differs")
    require(proof.get("existing_tasks_modified") is False and proof.get("production_coverage_changed") is False,
            "Control scope differs")
    validate_result(proof.get("result"), CONTROL_RESULT)
    return validate_execution(proof.get("parallel_execution", {}), proof["result"], inspector_sha)


def load_gate(args):
    require(not sys.flags.optimize, "Qualification assertions must remain enabled")
    require(args.unit in UNITS, "Only the nine authorized production units are admitted; no unit0 bypass")
    require(args.parallel_qualification_task == CONTROL_TASK, "Qualification task differs")
    require(re.fullmatch(r"[0-9a-f]{64}", args.parallel_qualification_sha256 or ""), "Invalid qualification SHA")
    require(os.environ.get("V2V_FRESH_STATE_PROCESSES") == "4", "Exactly four qualified processes are required")
    require(all(os.environ.get(name) == "1" for name in THREAD_VARS), "Coordinator thread environment differs")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only verification is required")
    require(args.parallel_qualification.is_file() and args.parallel_qualification.stat().st_size <= 1048576,
            "Qualification receipt is absent or too large")
    raw = args.parallel_qualification.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == args.parallel_qualification_sha256, "Qualification artifact SHA differs")
    for filename, expected in SOURCES.items():
        require(sha(ROOT / filename) == expected, "Qualified source changed: " + filename)
    require(sha(args.route) == args.route_sha256, "Runtime route SHA differs")
    route = json.loads(args.route.read_bytes())
    pins = route.get("adapter_sources", {})
    for filename in (*SOURCES, "production_entry.py", "runtime_readonly.py", "qualified_query_cache_linux_entry.py"):
        require(pins.get(filename) == sha(ROOT / filename), "Runtime route omits or changes: " + filename)
    require(args.database_sha256 != CONTROL_RESULT["database_sha256"], "Historical unit0 is control-only")
    signature = validate_control(json.loads(raw), sha(ROOT / "runtime_readonly.py"))
    reference = dict(task=CONTROL_TASK, key=CONTROL_ARTIFACT, bytes=len(raw),
                     sha256=args.parallel_qualification_sha256, worker_source_sha256=CONTROL_WORKER_SHA)
    return signature, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", type=int, required=True)
    parser.add_argument("--parallel-qualification", type=Path, required=True)
    parser.add_argument("--parallel-qualification-sha256", required=True)
    parser.add_argument("--parallel-qualification-task", required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--route-sha256", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--runtime-only", action="store_true")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--database-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    signature, reference = load_gate(args)
    spec = importlib.util.spec_from_file_location("qualified_cpu4_production_delegate", ROOT / "parallel_qualified_linux_entry.py")
    delegate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = delegate
    spec.loader.exec_module(delegate)
    forwarded = [str(ROOT / "parallel_qualified_linux_entry.py"), "--route", str(args.route),
                 "--route-sha256", args.route_sha256]
    if args.preflight_only or args.runtime_only:
        forwarded.append("--preflight-only" if args.preflight_only else "--runtime-only")
    else:
        require(args.database is not None and args.output is not None and bool(args.database_sha256), "Database, SHA and output are required")
        forwarded += ["--database", str(args.database), "--database-sha256", args.database_sha256,
                      "--output", str(args.output)]
    previous_argv = sys.argv
    try:
        sys.argv = forwarded
        delegate.main()
        post_signature, post_reference = load_gate(args)
        require((post_signature, post_reference) == (signature, reference), "Qualification binding changed during execution")
        if args.preflight_only or args.runtime_only:
            print(json.dumps(dict(CPU4_production_qualification_gate_passed=True, unit=args.unit,
                                  parallel_qualification=reference, numeric_attempt_consumed=False)), flush=True)
            return
        result_path, binding_path = args.output / "result.json", args.output / "binding.json"
        report = json.loads(result_path.read_bytes())
        binding = json.loads(binding_path.read_bytes())
        require(report["binding"] == binding, "Runtime binding and result differ")
        require(binding["database_sha256"] == args.database_sha256, "Production database binding differs")
        validate_execution(report["parallel_execution"], report["result"], sha(ROOT / "runtime_readonly.py"), signature)
        binding.update(unit=args.unit, entry_sha256=sha(__file__),
                       qualified_parallel_entry_sha256=SOURCES["parallel_qualified_linux_entry.py"],
                       runtime_adapter="Linux_qualified_CPU4_production_wrapper_v1",
                       parallel_qualification_required=True, parallel_qualification=reference)
        report["binding"] = binding
        report["CPU4_production_qualification_gate_passed"] = True
        binding_path.write_text(json.dumps(binding, indent=2, allow_nan=False) + "\n")
        result_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (args.output / "production_entry_terminal.json").write_text(json.dumps(dict(passed=True, parallel_qualification=reference)) + "\n")
    except BaseException as error:
        if args.output is not None and args.output.is_dir():
            (args.output / "production_entry_terminal.json").write_text(json.dumps(dict(passed=False, error_type=type(error).__name__, parallel_qualification=reference)) + "\n")
        raise
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
