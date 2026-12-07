"""Bind native RBF recovery and history contrasts to each original test cohort."""
import json
from copy import deepcopy

from audit_native_baseline_inputs import COMPOSITION, ROOT, original_path
from read_native_metric_receipt import digest

EXCLUSIVE = 'exclusive_root_partition_regions_v1'
RECOVERY_OFF = 'exclusive_event_boundary_recovery_off_v1'
METHODS = ('rbf-bound-control','rbf-no-history','recovery-off-bound')
PRIORITY_METHOD = 'recovery-off-learned'
NATIVE_METHODS = (*METHODS, PRIORITY_METHOD)
AUDIT = 'native-rbf-ablation-input-readback.json'


def replay_configuration(row, method):
    if method == PRIORITY_METHOD:
        return dict(row['configurations']['recovery-off-bound'], allocation='learned')
    return row['configurations'][method]


def variants(configuration):
    if (configuration['method'] != 'rbf' or configuration['backend'] != EXCLUSIVE
            or configuration['allocation'] != 'bound' or configuration['history_features'] is not True
            or configuration['limits']['residual_partition_version'] != 1):
        raise ValueError('original exclusive learned-scorer / bound-allocation plan required')
    bound = deepcopy(configuration)
    no_history = deepcopy(bound)
    no_history['history_features'] = False
    recovery_off = deepcopy(bound)
    recovery_off['backend'] = RECOVERY_OFF
    recovery_off['limits']['recovery_off_version'] = 1
    return {'rbf-bound-control':bound,'rbf-no-history':no_history,'recovery-off-bound':recovery_off}


def main():
    identity_path = ROOT/'native-identity-baseline-input-readback.json'
    identity = json.loads(identity_path.read_bytes())
    originals_path = ROOT/'native-baseline-input-audit.json'
    originals = json.loads(originals_path.read_bytes())
    assert digest(COMPOSITION)==originals['composition_sha256']==identity['composition_sha256']
    assert digest(originals_path)==identity['audit_sha256']
    groups = {}
    for run in json.loads(COMPOSITION.read_bytes())['runs']:
        if run['split'] != 'official_test':
            continue
        seed = run['seed']
        delay = run['nominal_binding']['schedule']['remote_delay_us']
        key = f'{seed}/{delay}'
        row = identity['groups'][key]
        assert row['events']==1993 and row['sequences']==9
        assert row['schedule_sha256']==run['schedule']['sha256']
        assert row['cache_sha256']==run['cache_manifest']['sha256']
        assert row['checkpoint_sha256']==run['checkpoint']['sha256']
        expected, = [g for g in originals['groups'] if (g['seed'],g['delay_us'])==(seed,delay)]
        original = json.loads(original_path(run['configuration']).read_bytes())
        assert original == dict(expected['geometry_configuration'],method='rbf')
        assert original['nominal_schedule']==row['nominal_binding']['schedule']
        assert key not in groups
        groups[key] = dict(seed=seed,delay_us=delay,events=1993,sequences=9,
            schedule_sha256=row['schedule_sha256'],cache_sha256=row['cache_sha256'],
            checkpoint_sha256=row['checkpoint_sha256'],nominal_binding=row['nominal_binding'],
            original_configuration_sha256=run['configuration']['sha256'],
            configurations=variants(original))
        print('RBF_ABLATION_INPUT_READY',seed,delay,len(groups[key]['configurations']),flush=True)
    assert len(groups)==9 and set(groups)==set(identity['groups'])
    proof = dict(identity_input_readback_sha256=digest(identity_path),
        original_input_readback_sha256=digest(originals_path),
        composition_sha256=digest(COMPOSITION),reference_sha256=originals['reference_sha256'],
        frozen_git_revision=identity['frozen_git_revision'],groups=groups,
        requires_same_replay_control=True,official_replay_started=False,
        restricted_teacher_and_priority_binding_available=False)
    out = ROOT/AUDIT
    pending = out.with_suffix('.partial')
    pending.write_text(json.dumps(proof,indent=2)+'\n')
    pending.replace(out)
    return out


if __name__=='__main__':
    print(main(),flush=True)
