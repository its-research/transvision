"""Replay a frozen identity baseline with the approved V2V CI reference."""
import argparse
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from transvision.models.event_track_v2x import (
    forest_tracking, persistent_forest, persistent_probabilistic_tracking, tracking_v2,
)
from transvision.models.event_track_v2x.detection_cache_v2 import sha_file
from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
from transvision.models.event_track_v2x.forest_potentials import LearnedForestScorer
from transvision.models.event_track_v2x.paper_evaluation_policy import require_vehicle_binding, vehicle_binding
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
from transvision.models.event_track_v2x.paper_nominal_admission import validate
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol
from transvision.models.event_track_v2x.paper_runtime_selection import allocation_configuration, runtime

PRIORITY_METHOD = 'recovery-off-learned'


@contextmanager
def positive_size_ci(path, expected_sha256):
    """Use the reference only at CI call sites in this cohort process."""
    if sha_file(path) != expected_sha256:
        raise ValueError('unexpected V2V CI reference source')
    name = tracking_v2.__package__ + '._v2v_ci_reference'
    spec = spec_from_file_location(name, path)
    reference = module_from_spec(spec)
    sys.modules[name] = reference
    try:
        spec.loader.exec_module(reference)
        if inspect.getsource(reference.ci) != inspect.getsource(tracking_v2.ci):
            raise ValueError('the nominal CI path differs from the frozen scorer')
        sites = (forest_tracking, persistent_forest, persistent_probabilistic_tracking)
        original = tuple(site.ci for site in sites)
        counters = {'calls': 0, 'fallbacks': 0}

        def fuse(left, left_cov, right, right_cov, weight):
            mean, covariance, fallback = reference.v2v_positive_size_ci(
                left, left_cov, right, right_cov, weight)
            counters['calls'] += 1
            counters['fallbacks'] += int(fallback)
            return mean, covariance

        for site in sites:
            site.ci = fuse
        try:
            yield counters
        finally:
            for site, ci in zip(sites, original, strict=True):
                site.ci = ci
    finally:
        del sys.modules[name]


def run(root, group, method, ci_sha256):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = (1337, 2027, 3407)[group//3]
    delay = (0, 100000, 200000)[group%3]
    spec = json.loads((root/'inputs.json').read_bytes())[group]
    ablation = method in ('rbf-bound-control','rbf-no-history','recovery-off-bound', PRIORITY_METHOD)
    input_path = root/('native-rbf-ablation-input-readback.json' if ablation
                       else 'native-identity-baseline-input-readback.json')
    audit = json.loads(input_path.read_bytes())
    row = audit['groups'][f'{seed}/{delay}']
    if method == PRIORITY_METHOD:
        configuration = dict(row['configurations']['recovery-off-bound'], allocation='learned')
    else:
        configuration = row['configurations'][method] if ablation else row['methods'][method]['configuration']
    schedule = root/spec['schedule']
    assert sha_file(schedule) == spec['schedule_sha256'] == row['schedule_sha256']
    events = [json.loads(line) for line in schedule.open()]
    assert len(events) == row['events'] == 1993
    assert spec['cache_sha256'] == row['cache_sha256']
    cache = NativePaperCache(root/spec['cache'], spec['cache_sha256'])
    require_vehicle_binding(json.loads(cache.manifest_json)['producer'])

    admission = json.loads((root/f'nominal-admission-{seed}.json').read_bytes())
    for record in admission.values():
        record['path'] = str(root/record['path'])
    with TemporaryDirectory() as temp:
        relocated = Path(temp)/'nominal-admission.json'
        relocated.write_text(json.dumps(admission, sort_keys=True))
        nominal = validate(cache, events, configuration, relocated, sha_file(relocated))
    assert all(nominal[k] == v for k,v in row['nominal_binding'].items() if k != 'admission_sha256')

    model, checkpoint = load_identity_checkpoint(
        root/f'identity-{seed}', row['checkpoint_sha256'],
        config=forest_tracking.PaperForestTrackingConfig(**configuration['state']))
    if not configuration['history_features']:
        model = LearnedForestScorer(model.model, **model.options, history_enabled=False)
    assert checkpoint['dataset'] == 'v2v4real' and checkpoint['seed'] == seed and checkpoint['fixture'] is False
    assert checkpoint['frozen_cache_identity'] == frozen_cache_identity(cache)
    protocol = PaperProtocol('v2v4real', 'official_test', evaluation_class='vehicle')
    binding = dict(vehicle_binding(), candidate_protocol=protocol.candidates,
                   dataset=protocol.dataset, fit_split='train', seed=seed,
                   checkpoint_sha256=row['checkpoint_sha256'], model_sha256=checkpoint['model_sha256'],
                   nominal_schedule_binding=nominal, cohort=group,
                   identity_input_audit_sha256=sha_file(input_path), ci_source_sha256=ci_sha256,
                   runner_sha256=sha_file(Path(__file__)), scorer_signature=model.signature,
                   history_features=configuration['history_features'])
    replay_options = {}
    if method == PRIORITY_METHOD:
        from transvision.models.event_track_v2x.allocation_training import load_priority, training_binding

        metadata = json.loads((root/f'priority-{group}.json').read_bytes())
        pins = metadata['pins']
        policy, manifest = load_priority(root/f'priority-{group}', pins['priority_checkpoint_sha256'],
            binding=training_binding(allocation_configuration(configuration), model.signature, frozen_cache_identity(cache)))
        native = manifest['native_restricted_teacher']
        assert manifest['seed'] == native['seed'] == seed and native['delay_us'] == delay
        assert native['ci_source_sha256'] == ci_sha256
        assert manifest['policy_signature'] == pins['priority_policy_signature']
        assert manifest['training_manifest_sha256'] == pins['priority_training_manifest_sha256']
        assert manifest['weights_sha256'] == pins['priority_weights_sha256']
        binding.update(pins)
        replay_options['allocation_policy'] = policy
    output = root/f'{method}-output-{group}'
    print('NATIVE_IDENTITY_INPUT_READY', method, group, len(events), flush=True)
    with positive_size_ci(root/'v2v-ci-source.py', ci_sha256) as counters:
        receipt = runtime(configuration).replay(
            cache, events, output, protocol=protocol, configuration=configuration,
            scorer=model, model_binding=binding, **replay_options)
    assert receipt['completed_events'] == 1993 and len(receipt['completed_sequences']) == 9
    (output/'native-identity-ci-receipt.json').write_text(json.dumps(dict(
        cohort=group, method=method, seed=seed, delay_us=delay, ci_source_sha256=ci_sha256,
        replay_receipt_sha256=sha_file(output/'receipt.json'), **counters), indent=2)+'\n')
    print('NATIVE_IDENTITY_COMPLETE', method, group, receipt['completed_events'], counters, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('group', type=int, choices=range(9))
    cli.add_argument('method')
    cli.add_argument('ci_sha256')
    args = cli.parse_args()
    run(args.root, args.group, args.method, args.ci_sha256)
