"""Load the qualified restricted-support oracles without launching verification.

This source gate does not qualify CacheAdmission, the new producer/runtime,
terminal database bytes, or scientific results. Those remain caller gates.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


FROZEN = Path(__file__).resolve().parents[2] / (
    "recovery-off-1337-diagnostic-restart-20261010/independent-reader-v2")
PINS = {
    "restart_binding.py": "7a7f4ff700b14d4e8873de63edfd2b63d499d556c5bb9d3660f0ccccca2762af",
    "recovery_off_final_binding.py": "ecf01f336b5ff8ae19a205039e41782c1a23efba09c5a58f3d76f50992be7ad6",
    "rbf_nested_seen_val_v2_common.py": "58e616f116155b9bd2a9f0ed52b6b0ebc47895c6e9957271a6d88db51b6502ec",
    "recovery_off_structure_oracle.py": "b479a68567d2f497de819adf9e4d9e1c69742b540909b93f2cf942b91a756e67",
    "recovery_off_action_oracle.py": "0863e11472b5345ccc57c41cb9cb7a189c7e4e349b67c9c3460b720368778a02",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    try:
        spec.loader.exec_module(value)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return value


def load():
    for name, expected in PINS.items():
        path = FROZEN / name
        assert path.is_file() and not path.is_symlink()
        assert sha(path) == expected, name
    aliases = ("rbf_nested_seen_val_v2_common", "restart_binding")
    previous = {name: sys.modules.get(name) for name in aliases}
    try:
        for name in aliases:
            module(name, FROZEN / (name + ".py"))
        binding = module("_rbf_full46_restricted_binding", FROZEN / "recovery_off_final_binding.py")
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    software = binding.source_gate(FROZEN)
    model, cache, causal, fresh = binding.load_unchanged_oracles()
    structure = module("_rbf_full46_restricted_structure", FROZEN / "recovery_off_structure_oracle.py")
    action = module("_rbf_full46_restricted_action", FROZEN / "recovery_off_action_oracle.py")

    def restricted_action(path, digest, progress):
        # Frozen action verifies via an import inside its function. Bind that
        # name for the call so an unrelated module cannot supply replay_contexts.
        with binding.aliases({"recovery_off_structure_oracle": structure}):
            return action.verify_database(path, digest, progress=progress)

    oracles = {
        "runtime_raw_cache203_context": cache.verify_database,
        "structure": structure.verify_database,
        "causal": causal.verify_database,
        "fresh_state": fresh.verify_database,
        "conditional_action_search": restricted_action,
    }
    return dict(oracles=oracles, cache_module=cache, model_module=model,
                software=software, real_database_audits_executed=False,
                current_runtime_admitted=False, full_scientific_acceptance=False)


if __name__ == "__main__":
    loaded = load()
    print(json.dumps({"oracle_names": sorted(loaded["oracles"]),
                      "software": loaded["software"],
                      "real_database_audits_executed": False,
                      "current_runtime_admitted": False,
                      "full_scientific_acceptance": False}))
