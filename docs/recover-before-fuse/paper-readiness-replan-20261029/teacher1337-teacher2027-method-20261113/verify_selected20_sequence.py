"""Bind a selected sequence's archived native SQLite to the frozen numerical oracles."""

import hashlib
import json
from pathlib import Path
import shutil

from clearml import Task

from readback_selected20 import (
    MEMBERS, PRODUCER, SELECTED, metadata, read_rank, read_small_artifact, upload_report,
)
from verify_factor_rows import verify_factor_rows


def file_pin(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'Expected an ordinary file: {path}')
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
            size += len(block)
    return {'bytes': size, 'sha256': digest.hexdigest()}

def load_clearml_readback(readback_task_id):
    """Load completed independent readback evidence and bind it to current registrations."""
    assert readback_task_id != PRODUCER
    reader = Task.get_task(task_id=readback_task_id)
    producer = Task.get_task(task_id=PRODUCER)
    assert str(reader.status) == str(producer.status) == 'completed'
    reports = reader.artifacts
    summary = read_small_artifact(reports['readback-summary'])
    assert summary['producer'] == PRODUCER and summary['readback_task'] == readback_task_id
    assert summary['selected_sequences'] == SELECTED and summary['complete_byte_readback'] is True
    assert summary['archive_count'] == 4 and summary['member_count'] == 20 * len(MEMBERS)
    assert summary['production_recipe_SHA256'] == producer.get_parameters()['General/recipe_sha256']
    ranks = [f'replay-rank{i}' for i in range(4)]
    source_keys = {'receipt', 'exclusive-source-manifest', *ranks}
    source_pins = {key: metadata(producer.artifacts[key]) for key in source_keys}
    assert source_pins == summary['producer_artifacts']

    ranks_readback = {}
    for rank, key in enumerate(ranks):
        report_key = key + '-readback'
        artifact = reports[report_key]
        assert {'bytes': artifact.size, 'sha256': artifact.hash} == summary['ranked_readback_reports'][report_key]
        result = read_small_artifact(artifact)
        assert result['rank'] == rank and result['artifact'] == source_pins[key]
        assert set(result['files']) == set(SELECTED[rank::4])
        assert all(set(files) == MEMBERS for files in result['files'].values())
        assert result['complete_archive_SHA_and_EOF'] is result['all_members_read_in_full'] is True
        ranks_readback[rank] = result
    return summary, ranks_readback


def load_forward_rows(plan, reference_dir):
    """Read the frozen forward files once and pin the exact bytes parsed."""
    rows = {sequence: [] for sequence in SELECTED}
    counts = {}
    assets = plan['forward_outputs']
    assert [asset['key'] for asset in assets] == [f'predictions-rank{i}' for i in range(4)]
    for asset in assets:
        path = reference_dir / (asset['key'] + '.jsonl')
        assert path.is_file() and not path.is_symlink()
        digest = hashlib.sha256()
        size = 0
        with path.open('rb') as stream:
            for line in stream:
                size += len(line)
                if size > asset['bytes']:
                    raise ValueError(f'Forward reference size exceeded: {path.name}')
                digest.update(line)
                row = json.loads(line)
                sequence = row['sequence_id']
                assert row['row'] == counts.get(sequence, 0)
                counts[sequence] = row['row'] + 1
                if sequence in rows:
                    rows[sequence].append(row)
        assert (size, digest.hexdigest()) == (asset['bytes'], asset['sha256'])
    assert len(counts) == 46 and sum(counts.values()) == 229212
    assert all(rows.values()) and sum(map(len, rows.values())) == 131917
    return rows


def verify_sequence(sequence, directory, readback, rank_readback, plan,
                    reference_rows, driver, oracles, admission, progress):
    """Run the six unchanged oracles and independent factor comparison on one sequence.

    The caller fetches the producer, its completed readback task's reports and the
    plan-pinned forward rows through ClearML. This binding checks the staged files
    against those readback reports both before and after numerical work.
    """
    assert readback['producer'] == PRODUCER and readback['complete_byte_readback'] is True
    assert readback['selected_sequences'] == SELECTED and plan['selected_sequences'] == SELECTED
    plan_bytes = json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    assert hashlib.sha256(plan_bytes).hexdigest() == readback['production_recipe_SHA256']
    rank = SELECTED.index(sequence) % 4
    assert rank_readback['rank'] == rank
    assert rank_readback['complete_archive_SHA_and_EOF'] is True
    assert rank_readback['all_members_read_in_full'] is True
    assert rank_readback['artifact'] == readback['producer_artifacts'][f'replay-rank{rank}']
    members = rank_readback['files'][sequence]
    assert set(members) == MEMBERS
    assert set(path.name for path in directory.iterdir()) == MEMBERS
    assert {name: file_pin(directory / name) for name in members} == members

    assert admission.seed == plan['seed'] == 1337
    assert admission.binding['final_model_sha256'] == plan['final_refit_model_sha256']
    assert admission.binding['checkpoint_sha256'] == plan['checkpoint']['sha256']
    assert admission.binding['cache_manifest_sha256'] == plan['cache_manifest']['sha256']
    assert admission.binding['schedule_sha256'] == plan['events']['sha256']
    events = readback['expected_events_by_sequence'][sequence]
    assert len(admission.events[sequence]) == events > 0

    database = directory / 'sequence-0.sqlite'
    database_sha = members['sequence-0.sqlite']['sha256']
    factors = verify_factor_rows(database, reference_rows, admission.origins[sequence])
    numerical = driver.verify_sequence(database, database_sha, oracles, admission, progress)
    context = numerical['runtime_raw_cache203_context']
    assert context['complete_original_sequence'] is True
    assert context['final_model_sha256'] == admission.binding['final_model_sha256']
    assert context['rows'] == factors['rows']
    assert numerical['targets']['events'] == events
    assert numerical['action']['capacity_undecided_counted_as_optimal'] is False
    assert {name: file_pin(directory / name) for name in members} == members

    return dict(producer=PRODUCER, seed=1337, rank=rank, sequence_id=sequence,
                database_sha256=database_sha, events=events, factor_parity=factors,
                numerical=numerical, sequence_accepted=True)


def stage_rank(rank, root, summary, rank_readback):
    key = f'replay-rank{rank}'
    producer = Task.get_task(task_id=PRODUCER)
    assert str(producer.status) == 'completed'
    artifact = producer.artifacts[key]
    assert metadata(artifact) == rank_readback['artifact'] == summary['producer_artifacts'][key]
    staged_bytes = sum(pin['bytes'] for files in rank_readback['files'].values() for pin in files.values())
    if shutil.disk_usage(root).free < staged_bytes:
        raise RuntimeError(f'Rank {rank} requires {staged_bytes} bytes of staging space')
    assert read_rank(artifact, rank, root) == rank_readback['files']
    return producer


def publish_sequence(task, sequence, root, summary, result):
    result['numerical_task'] = task.id
    result['readback_task'] = summary['readback_task']
    result['production_recipe_SHA256'] = summary['production_recipe_SHA256']
    report_key = f'numerical-{sequence}'
    path = root / (report_key + '.json')
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return upload_report(task, report_key, path)

