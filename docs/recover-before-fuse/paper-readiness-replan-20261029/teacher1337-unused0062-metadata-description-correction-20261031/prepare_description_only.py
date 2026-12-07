"""Version the unused 0062 description; never stage or run numerical work."""
from pathlib import Path
import copy
import datetime
import hashlib
import json
import shutil

NEW = Path(__file__).resolve().parent
OLD = NEW.parent / 'teacher1337-sequence0062-complete-numeric-preparation-20261031'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reference(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    for mode in ('stage', 'preflight', 'numeric'):
        assert not (OLD / (mode + '-local-once-request.json')).exists()
        assert not (NEW / (mode + '-local-once-request.json')).exists()
    preparation = json.loads((OLD / 'complete-entry-and-collection-preparation.json').read_bytes())
    before_path = OLD / 'first0062-complete-cache-candidate-contract.json'
    before = json.loads(before_path.read_bytes())
    before_manifest = json.loads((OLD / 'candidate-stage-manifest.json').read_bytes())
    for name in ('contract', 'manifest', 'controller', 'collector'):
        pin = preparation[name]
        assert Path(pin['path']).stat().st_size == pin['bytes']
        assert digest(pin['path']) == pin['sha256']
    assert (before['expected_events'], before['expected_factor_rows']) == (182, 7119)
    storage = json.loads((OLD / 'independent_storage.json').read_bytes())
    assert storage['witnesses'] == 22854 and len(storage['tables']) == 214

    copied = []
    for source in sorted(OLD.glob('*.py')):
        if source.name.startswith('prepare_'):
            continue
        destination = NEW / source.name
        assert not destination.exists()
        shutil.copyfile(source, destination)
        assert destination.read_bytes() == source.read_bytes()
        copied.append(dict(old=reference(source), current=reference(destination)))
    for pin in before['metadata'].values():
        source = OLD / pin['name']
        assert source.stat().st_size == pin['bytes'] and digest(source) == pin['sha256']
        destination = NEW / pin['name']
        assert not destination.exists()
        shutil.copyfile(source, destination)

    current = copy.deepcopy(before)
    current['scope'] = (
        'Preparation only: original0062 182events,7119factor rows,six frozen '
        'independent checks;semantic1e-8/factor1e-4,no staging or numerical execution.'
    )
    current['verification_source_chain']['transport_proofs_scope'] = (
        'Prior0030Mac and0032Linux controls for unchanged reader;0062 must independently '
        'reread all22854 own witnesses and214 typed tables before numeric checks.'
    )
    normalized = copy.deepcopy(current)
    normalized['scope'] = before['scope']
    normalized['verification_source_chain']['transport_proofs_scope'] = before['verification_source_chain']['transport_proofs_scope']
    assert normalized == before
    contract_path = NEW / before_path.name
    write(contract_path, current)

    manifest = copy.deepcopy(before_manifest)
    for pin in manifest['files']:
        source = Path(pin['source'])
        if source.is_relative_to(OLD):
            replacement = NEW / source.relative_to(OLD)
            assert replacement.is_file()
            if source != before_path:
                assert replacement.read_bytes() == source.read_bytes()
            pin.update(source=str(replacement), bytes=replacement.stat().st_size,
                       sha256=digest(replacement))
        else:
            assert source.stat().st_size == pin['bytes'] and digest(source) == pin['sha256']
    manifest['total_bytes'] = sum(pin['bytes'] for pin in manifest['files'])
    assert len(manifest['files']) == 19
    write(NEW / 'candidate-stage-manifest.json', manifest)
    for name in ('run_first0062_complete_cache_candidate.py', 'preflight_first0062_complete_cache_candidate.py',
                 'control_first0062_once.py', 'collect_first0062_once.py', 'batch_source_admission.py'):
        assert (NEW / name).read_bytes() == (OLD / name).read_bytes()
    write(NEW / 'description-only-diff-proof.json', dict(
        at=datetime.datetime.now().astimezone().isoformat(),
        kind='unused0062_description_only_correction_v1',
        old_preparation=reference(OLD / 'complete-entry-and-collection-preparation.json'),
        old_contract=reference(before_path), current_contract=reference(contract_path),
        old_manifest=reference(OLD / 'candidate-stage-manifest.json'),
        current_manifest=reference(NEW / 'candidate-stage-manifest.json'),
        changed_contract_fields=['scope', 'verification_source_chain.transport_proofs_scope'],
        actual_counts=dict(events=182, factor_rows=7119, witnesses=22854, typed_tables=214),
        original_runtime_source_files_byte_equal=copied,
        all_other_contract_values_exactly_unchanged=True,
        all19_candidate_files_full_SHA_verified=True,
        local_once_markers_absent=True, remote_unused_state_not_inferred=True,
        source_stage_or_numeric_or_Task_calls=0, original_candidate_preserved=True,
        full_numeric_qualification=False, goal_complete=False,
    ))
    print(json.dumps(dict(directory=str(NEW), only_contract_descriptions_changed=True,
                          code_files_byte_equal=len(copied), stage_files=19,
                          stage_bytes=manifest['total_bytes'], numerical_execution=False)))


if __name__ == '__main__':
    main()
