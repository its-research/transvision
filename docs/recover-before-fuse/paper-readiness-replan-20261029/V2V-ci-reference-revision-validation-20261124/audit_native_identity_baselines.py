"""Bind the published identity-based baselines to the native V2V cohorts."""
import hashlib
import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

from audit_native_baseline_inputs import COMPOSITION, REPO, ROOT, index_cache, original_path
from read_native_metric_receipt import digest

CONFIGS = ('single_vehicle', 'single_remote', 'jpda', 'pkf',
           *(f'{method}-k{width}' for method in ('topk', 'mht') for width in (1, 4, 16, 64)))


def main():
    from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
    from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity, row_protocol
    from transvision.models.event_track_v2x.paper_nominal_admission import validate

    audit = ROOT/'native-baseline-input-audit.json'
    proof = json.loads(audit.read_bytes())
    load = ROOT/'identity-frozen-load-readback.json'
    loaded = json.loads(load.read_bytes())
    assert loaded['frozen_git_revision'] == proof['frozen_git_revision']
    checks = {row['seed']: row for row in loaded['readback']}
    assert set(checks) == {1337, 2027, 3407}
    assert digest(COMPOSITION) == proof['composition_sha256']
    basis = {(row['seed'], row['delay_us']): row for row in proof['groups']}

    configs = {}
    for name in CONFIGS:
        path = f'configs/event_track_v2x/paper/{name}.json'
        raw = subprocess.check_output(
            ['git', 'show', f"{proof['frozen_git_revision']}:{path}"], cwd=REPO)
        pin = hashlib.sha256(raw).hexdigest()
        assert digest(REPO/path) == pin
        config = json.loads(raw)
        assert config['state']['ci_weight'] == .5 and config['allocation'] == 'bound'
        configs[name] = (pin, config)

    caches, rows = {}, {}
    official = [row for row in json.loads(COMPOSITION.read_bytes())['runs']
                if row['split'] == 'official_test']
    with TemporaryDirectory() as tmp:
        for row in official:
            seed = row['seed']
            sha = row['cache_manifest']['sha256']
            checkpoint_path = original_path(row['checkpoint'])
            checkpoint = json.loads(checkpoint_path.read_bytes())
            assert row['checkpoint']['sha256'] == checks[seed]['checkpoint_sha256']
            assert checkpoint['dataset'] == 'v2v4real' and checkpoint['data_split'] == 'train'
            assert checkpoint['fixture'] is False and checkpoint['weights']['sha256'] == checks[seed]['weights_sha256']
            if seed not in caches:
                caches[seed] = index_cache(original_path(row['cache_manifest']), sha)
            cache = caches[seed]
            assert cache.manifest_sha256 == sha and frozen_cache_identity(cache) == checkpoint['frozen_cache_identity']
            events = [json.loads(line) for line in original_path(row['schedule']).open()]
            delay = row['nominal_binding']['schedule']['remote_delay_us']
            reference = basis[(seed, delay)]
            assert len(events) == reference['events'] == 1993
            assert row['schedule']['sha256'] == reference['schedule_sha256']

            admission = json.loads(original_path(row['nominal_admission']).read_bytes())
            for asset in admission.values():
                asset['path'] = str(original_path(asset))
            relocated = Path(tmp)/'admission.json'
            relocated.write_text(json.dumps(admission, sort_keys=True))
            # Nominal admission consumes the nominal schedule only. Each
            # baseline carries these same fields in its resolved config.
            schedule_spec = row['nominal_binding']['schedule']
            binding = validate(cache, events, {'nominal_schedule': schedule_spec}, relocated, digest(relocated))
            expected = reference['relocated_nominal_binding']
            assert all(binding[k] == v for k,v in expected.items() if k != 'admission_sha256')

            side_counts = {side: sum(any(delivery['side'] == side for delivery in e['deliveries']) for e in events)
                           for side in ('vehicle-side', 'infrastructure-side')}
            assert side_counts == {'vehicle-side': 1993, 'infrastructure-side': 1984 if delay == 200000 else 1993}
            methods = {}
            for name, (pin, config) in configs.items():
                recipe = row_protocol(PaperForestTrackingConfig(**config['state']))
                assert recipe == checkpoint['row_protocol']
                resolved = dict(config, nominal_schedule=schedule_spec)
                methods[name] = dict(
                    frozen_configuration_sha256=pin, configuration=resolved,
                    eligible_delivery_events=(side_counts['vehicle-side'] if name == 'single_vehicle'
                        else side_counts['infrastructure-side'] if name == 'single_remote' else len(events)))
            key = f'{seed}/{delay}'
            assert key not in rows
            rows[key] = dict(seed=seed, delay_us=delay, events=len(events), sequences=len({e['sequence_id'] for e in events}),
                             schedule_sha256=row['schedule']['sha256'], cache_sha256=sha,
                             checkpoint_sha256=row['checkpoint']['sha256'], paper_eligible=checkpoint['paper_eligible'],
                             nominal_binding=binding, side_counts=side_counts, methods=methods)
            print('IDENTITY_BASELINE_INPUT_READY', seed, delay, len(methods), flush=True)

    assert len(rows) == len(basis) == 9
    output = ROOT/'native-identity-baseline-input-readback.json'
    evidence = dict(audit_sha256=digest(audit), checkpoint_load_readback_sha256=digest(load),
                    composition_sha256=digest(COMPOSITION), frozen_git_revision=proof['frozen_git_revision'],
                    configurations=list(CONFIGS), groups=rows, replay_run=False)
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(evidence, indent=2)+'\n')
    pending.replace(output)
    print(output, flush=True)


if __name__ == '__main__':
    main()
