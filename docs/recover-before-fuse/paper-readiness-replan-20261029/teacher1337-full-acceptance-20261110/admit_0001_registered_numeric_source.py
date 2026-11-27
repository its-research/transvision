"""Validate the independently reread original rank-1 source for 0001."""
import hashlib
import json
from pathlib import Path

TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
ARCHIVE_SHA = '49916c0eaaa163b8ae93eb98bbee3bcecdebb5bc519b61de593ab9dd55f3ef2f'
ARCHIVE_BYTES = 52923689372


def admit_batch_source(source, terminal, contract, metadata_root):
    assert source['sequence'] == contract['sequence_id'] == '0001'
    assert source['seed'] == contract['seed'] == 1337
    assert source['source_task'] == contract['task_id'] == TASK
    assert source['events'] == contract['expected_events'] == 183
    assert source['expected_factor_rows_not_executed'] == contract['expected_factor_rows'] == 5664
    assert contract['artifact'] == 'replay-rank1'
    assert terminal['archive_sha256'] == contract['archive_sha256'] == ARCHIVE_SHA
    assert terminal['archive_bytes'] == contract['archive_bytes'] == ARCHIVE_BYTES
    assert terminal['full_archive_SHA_and_exact_EOF_passed'] is True
    assert terminal['all_original_seven_SHA_passed'] is True
    assert terminal['model_or_numeric_execution'] is False
    for key, document in [('source_preparation', source), ('source_terminal', terminal)]:
        pin = contract['metadata'][key]
        assert Path(pin['name']).name == pin['name']
        path = Path(metadata_root) / pin['name']
        assert not any(p.is_symlink() for p in (path, *path.parents))
        raw = path.read_bytes()
        assert len(raw) == pin['bytes'] and hashlib.sha256(raw).hexdigest() == pin['sha256']
        assert json.loads(raw) == document
    files = source['original_files']
    assert files == contract['original_files'] and len(files) == 7
    assert source['database'] == contract['original_database']
    assert terminal['original_seven'] == {
        row['archive_member']: dict(bytes=row['bytes'], sha256=row['sha256']) for row in files}
    result = {Path(row['archive_member']).name: row for row in files}
    assert set(result) == {'audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
                           'resources.json', 'sequence-0.sqlite', 'timings.json'}
    assert result['sequence-0.sqlite'] == source['database']
    return result
