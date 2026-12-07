"""Run only on Linux: metadata controls, no framework/model/GPU computation."""
import hashlib
import json
from pathlib import Path
from original_runtime_contract import validate_runtime


def main():
    original = dict(python="3.8.20", torch="1.13.0+cu116", torch_cuda="11.6",
                    physical_ranks=4, logical_streams=8, microbatch=6,
                    microsteps_per_update=2, effective_batch=48)
    result = validate_runtime(original)
    assert result["declared_runtime_contract_passed"]
    assert not any(value for key, value in result.items()
                   if key != "declared_runtime_contract_passed")
    failures = []
    for key in original:
        missing = dict(original)
        del missing[key]
        failures.append(missing)
    for key, value in [("python", "3.8.19"), ("python", "3.12.3"),
                       ("torch", "1.9.1+cu111"), ("torch", "2.6.0+cu124"),
                       ("torch", "1.13.0"), ("torch_cuda", "12.4"),
                       ("physical_ranks", 8), ("physical_ranks", 4.0),
                       ("physical_ranks", True), ("logical_streams", 4),
                       ("microbatch", 12), ("microsteps_per_update", 1),
                       ("effective_batch", 24)]:
        candidate = dict(original)
        candidate[key] = value
        failures.append(candidate)
    failures.extend([None, [], "runtime"])
    for candidate in failures:
        try:
            validate_runtime(candidate)
        except ValueError:
            continue
        raise AssertionError("invalid declaration accepted: " + repr(candidate))
    sources = {}
    for name in ["original_runtime_contract.py", "check_original_runtime_contract.py"]:
        data = Path(name).read_bytes()
        sources[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    report = dict(scope="software metadata controls only", positive_controls=1,
                  rejection_controls=len(failures), sources=sources,
                  Mac_computation=False, model_executed=False,
                  original_runtime_executed=False, real_four_card_qualified=False)
    Path("runtime-contract-controls.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
