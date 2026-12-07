"""Strict diagnostic-restart plan binding; does not grant cohort acceptance."""
import copy
import hashlib
import json

RUNTIME = 'transvision/models/event_track_v2x/recovery_off_paper_runtime.py'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def validate_restart(old_plan, new_plan, binding, registered_script):
    if new_plan['seed'] != binding['seed'] or new_plan['world_size'] != 4:
        raise ValueError('wrong seed or original rank count')
    if hashlib.sha256(registered_script).hexdigest() != binding['bootstrap_sha256']:
        raise ValueError('registered producer source differs')
    if hashlib.sha256(canonical(new_plan)).hexdigest() != binding['recipe_sha256']:
        raise ValueError('registered recipe differs')
    expected = copy.deepcopy(old_plan)
    expected['bootstrap_sha256'] = binding['bootstrap_sha256']
    expected['exclusive_patches'][RUNTIME] = binding['diagnostic_runtime_sha256']
    if new_plan != expected:
        raise ValueError('change beyond diagnostic producer and runtime source')
    return {'restart_input_model_limits_partition_binding_verified': True,
            'full_byte_and_semantic_acceptance_proven': False,
            'old_experiment_acceptance_inherited': False}
