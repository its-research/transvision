"""Pure metadata gate; does not import torch or qualify real training."""


def validate_runtime(metadata):
    expected = {
        "python": "3.8.20",
        "torch": "1.13.0+cu116",
        "torch_cuda": "11.6",
        "physical_ranks": 4,
        "logical_streams": 8,
        "microbatch": 6,
        "microsteps_per_update": 2,
        "effective_batch": 48,
    }
    if type(metadata) is not dict:
        raise ValueError("runtime metadata must be a dictionary")
    for key, value in expected.items():
        actual = metadata.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError("original runtime contract mismatch: " + key)
    # This gate verifies declarations only. Actual UUID exclusivity, sampler,
    # BN/cache/RNG, loss collectives, FP16, gradients and optimizer still need
    # independent runtime evidence before a model qualification may succeed.
    return {
        "declared_runtime_contract_passed": True,
        "actual_four_gpu_admission_passed": False,
        "actual_model_step_qualified": False,
        "full_training_authorized_by_this_gate": False,
    }
