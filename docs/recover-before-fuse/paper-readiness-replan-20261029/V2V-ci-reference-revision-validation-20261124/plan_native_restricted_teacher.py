"""Compile train-only restricted-support teacher inputs using frozen V2V assets."""
import hashlib
import json
from pathlib import Path
import tarfile

from dispatch_native_resource_measurement import artifacts
from collect_native_clearml import CoverageReader
from prepare_native_rbf_ablation_inputs import ROOT, variants
from read_native_metric_receipt import digest
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol, SEEDS
from transvision.models.event_track_v2x.paper_runtime_selection import allocation_configuration


def checked_document(record):
    raw = Path(record['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['sha256']:
        raise ValueError(f"original train input changed: {record['path']}")
    return json.loads(raw)


def package(root, name, asset):
    path = root / name
    receipt = json.loads(path.read_bytes())
    archive = Path(receipt['archive'])
    if (receipt['archive_sha256'], receipt['archive_bytes']) != (asset['sha256'], asset['bytes']):
        raise ValueError(f'registered package differs: {name}')
    if digest(archive) != asset['sha256']:
        raise ValueError(f'local package differs: {name}')
    return receipt['members'], tarfile.open(archive)


def member(archive, pins, path):
    with archive.extractfile(path) as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != pins[path]:
        raise ValueError(f'packaged input differs: {path}')
    return raw


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def main():
    protocol = PaperProtocol('v2v4real', 'train', evaluation_class='vehicle')
    protocol.require_train()
    assets = artifacts(CoverageReader())
    accepted_path = ROOT / 'native-resource-train-input-readback.json'
    accepted = json.loads(accepted_path.read_bytes())
    assert accepted['official_train_only'] is True
    train_pins, train = package(ROOT, 'native-resource-train-input-package.json', assets['data'])
    models_pins, models = package(ROOT, 'native-resource-train-model-package.json', assets['models'])
    code_pins, code = package(ROOT, 'native-resource-measurement-code-package.json', assets['code'])
    ci_path = 'v2v-ci-source.py'
    with code:
        member(code, code_pins, ci_path)
    entry = json.loads((ROOT/'native-resource-measurement-entry-control.json').read_bytes())
    assert {r['ci_reference_sha256'] for r in entry['by_delay_us'].values()} == {code_pins[ci_path]}
    rows = []
    with train, models:
        index = json.loads(member(train, train_pins, 'resource-train-inputs.json'))
        assert index['protocol'] == accepted['protocol']
        assert index['registered_train_cache_source']['asset'] == assets['cache']
        for delay in (0, 100000, 200000):
            for seed in SEEDS:
                group = str(seed)
                source = accepted['groups_by_delay_us'][str(delay)][group]
                staged = index['seed_inputs'][str(delay)][group]
                original = checked_document(source['original_configuration'])
                teacher = dict(variants(original)['recovery-off-bound'], allocation='teacher')
                learned = dict(teacher, allocation='learned')
                assert allocation_configuration(teacher) == allocation_configuration(learned)
                assert teacher['nominal_schedule']['remote_delay_us'] == delay
                schedule = staged['schedule']
                schedule_bytes = member(train, train_pins, schedule['path'])
                assert schedule['sha256'] == train_pins[schedule['path']] == source['schedule']['sha256']
                events = tuple(map(json.loads, schedule_bytes.splitlines()))
                keys = {(r['sequence_id'], r['frame_id']) for r in events}
                sequences = sorted({r['sequence_id'] for r in events})
                assert len(keys) == len(events) == accepted['events_per_group'] == 7105
                assert len(sequences) == accepted['sequences'] == 32
                cache_pin = index['registered_train_cache_source']['cache_manifest_sha256'][staged['cache']]
                assert cache_pin == staged['cache_manifest_sha256'] == source['cache_manifest']['sha256']
                nominal = index['nominal_admissions'][group]
                admission = json.loads(member(train, train_pins, nominal))
                for role, record in admission.items():
                    assert record['sha256'] == train_pins[record['path']] == source['resolved_nominal_admission'][role]['sha256']
                ck_path = f'models/{seed}/checkpoint.json'
                ck = json.loads(member(models, models_pins, ck_path))
                assert models_pins[ck_path] == staged['checkpoint_sha256'] == source['checkpoint']['sha256']
                assert ck['seed'] == seed and ck['data_split'] == protocol.split and ck['fixture'] is False
                assert ck['frozen_cache_identity'] == accepted['seed_frozen_identities'][group]
                weights = ck['weights']
                assert models_pins[str(Path(ck_path).parent / weights['path'])] == weights['sha256']
                rows.append(dict(seed=seed, delay_us=delay, events=len(events), sequences=sequences,
                    cache_manifest_sha256=cache_pin, schedule=schedule,
                    nominal_admission=dict(path=nominal, sha256=train_pins[nominal]),
                    checkpoint=dict(path=ck_path, sha256=models_pins[ck_path]),
                    original_configuration_sha256=source['original_configuration']['sha256'],
                    teacher_configuration=teacher, teacher_configuration_sha256=hashlib.sha256(canonical(teacher)).hexdigest(),
                    learned_configuration=learned, learned_configuration_sha256=hashlib.sha256(canonical(learned)).hexdigest()))
    reference = json.loads((ROOT/'project-acceptance-reference.json').read_bytes())
    assert reference['status'] == 'adopted' and reference['scope'] == 'V2V'
    path = ROOT / 'native-restricted-teacher-input-plan.json'
    report = dict(kind='v2v_native_restricted_teacher_input_plan_v1',
        producer_sha256=digest(Path(__file__)), train_readback_sha256=digest(accepted_path),
        assets={k: assets[k] for k in ('data', 'models', 'cache', 'code')},
        project_acceptance_reference_sha256=digest(ROOT/'project-acceptance-reference.json'),
        accepted_ci_definition_sha256=reference['sources']['positive_candidate.py'],
        runtime_ci_source=dict(path=ci_path, sha256=code_pins[ci_path]),
        support='conditional_on_irreversibly_pruned_support',
        groups=rows, teacher_replay_started=False, priority_checkpoints_available=False)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(path)
    print(path, len(rows), sum(r['events'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
