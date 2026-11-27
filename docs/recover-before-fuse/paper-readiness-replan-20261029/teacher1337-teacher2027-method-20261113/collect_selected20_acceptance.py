"""Re-read accepted ClearML evidence before joining the original and new cohorts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from clearml import Task

from readback_selected20 import PRODUCER, SELECTED, read_small_artifact
from verify_selected20_sequence import load_clearml_readback


BASELINE_SHA = 'cab4ec4da6a53b3c2a56f1491abaee8191f2527a46547b7f5fab25daad06f1b6'


def pinned_report(artifact, pin):
    assert (artifact.size, artifact.hash) == (pin['bytes'], pin['sha256'])
    return read_small_artifact(artifact)


def collect_rank(rank, task_id, summary, readback, baseline_rows, common_binding):
    task = Task.get_task(task_id=task_id)
    assert str(task.status) == 'completed'
    artifacts = task.artifacts
    seal_artifact = artifacts['numerical-summary']
    seal = read_small_artifact(seal_artifact)
    recipe = summary['production_recipe_SHA256']
    reader = summary['readback_task']
    assert task_id not in {PRODUCER, reader}
    assert (seal['producer'], seal['readback_task'], seal['numerical_task'], seal['rank']) == (PRODUCER, reader, task_id, rank)
    assert seal['rank_accepted'] is True and seal['production_recipe_SHA256'] == recipe
    source = pinned_report(artifacts['numerical-source-binding'], seal['source_binding'])
    assert source['original_constructor_binding_exact'] is True
    assert source['binding']['seed'] == 1337
    for key, digest in common_binding.items():
        assert source['binding'][key] == digest, f'Rank {rank} differs from the qualified cohort for {key}'
    assert source['whole_schedule_sequences'] == 46 and source['whole_schedule_events'] == 7445
    sequences = SELECTED[rank::4]
    assert set(seal['sequence_reports']) == set(sequences)
    rows = {}
    for sequence in sequences:
        pin = seal['sequence_reports'][sequence]
        key = f'numerical-{sequence}'
        proof = pinned_report(artifacts[key], pin)
        assert (proof['producer'], proof['readback_task'], proof['numerical_task']) == (PRODUCER, reader, task_id)
        assert proof['production_recipe_SHA256'] == recipe
        assert (proof['seed'], proof['rank'], proof['sequence_id']) == (1337, rank, sequence)
        assert proof['sequence_accepted'] is True
        database = readback['files'][sequence]['sequence-0.sqlite']
        assert proof['database_sha256'] == database['sha256']
        baseline = baseline_rows[sequence]
        factors = proof['factor_parity']
        numeric = proof['numerical']
        assert numeric['database_sha256'] == database['sha256']
        assert proof['events'] == summary['expected_events_by_sequence'][sequence] == baseline['events']
        assert numeric['targets']['events'] == proof['events']
        assert numeric['runtime_raw_cache203_context']['complete_original_sequence'] is True
        assert numeric['action']['capacity_undecided_counted_as_optimal'] is False
        assert factors['full_original_factor_row_numeric_parity'] is True
        assert factors['atol'] == factors['rtol'] == 1e-4
        assert factors['rows'] == baseline['original_final_model_forward_rows']
        labels = numeric['targets']['labels']
        assert type(labels) is int and labels >= 0
        rows[sequence] = dict(
            sequence=sequence, rank=rank, events=proof['events'],
            source_task=PRODUCER, source_format='native SQLite',
            physical_database_SHA=database['sha256'], physical_database_bytes=database['bytes'],
            scoped_target_report_joined=True, factor_parity_accepted=True,
            teacher_model_improvement_labels=labels, factor_report=factors,
            evidence=dict(readback_task=reader, numerical_task=task_id,
                          artifact=key, rank_report_SHA256=seal_artifact.hash, **pin),
        )
    return rows


def main():
    if sys.flags.optimize:
        raise RuntimeError('Acceptance assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--readback-task', required=True)
    parser.add_argument('--numerical-tasks', nargs=4, required=True, metavar='RANK_TASK')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert len(set(args.numerical_tasks)) == 4
    raw = args.baseline.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASELINE_SHA
    baseline = json.loads(raw)
    old = set(baseline['full_scoped_qualified_sequence_ids'])
    catalog = {row['sequence']: row for row in baseline['rows']}
    assert len(old) == 26 and not old.intersection(SELECTED)
    assert old.union(SELECTED) == set(catalog) and len(catalog) == len(baseline['rows']) == 46
    assert all(catalog[s]['scoped_target_report_joined'] is catalog[s]['factor_parity_accepted'] is True for s in old)
    summary, ranks = load_clearml_readback(args.readback_task)
    common_binding = baseline['common_source_model_binding']
    additions = {}
    for rank, task_id in enumerate(args.numerical_tasks):
        additions.update(collect_rank(rank, task_id, summary, ranks[rank], catalog, common_binding))
    assert set(additions) == set(SELECTED)
    rows = {s: catalog[s] for s in old} | additions
    events = sum(row['events'] for row in rows.values())
    factor_rows = baseline['factor_qualified_rows'] + sum(row['factor_report']['rows'] for row in additions.values())
    labels = baseline['full_scoped_qualified_labels'] + sum(row['teacher_model_improvement_labels'] for row in additions.values())
    assert events == baseline['required_events'] == 7445
    assert factor_rows == baseline['full_original_forward_rows'] == 229212
    result = dict(
        kind='teacher1337_mixed_producer_qualified_index_v1', seed=1337,
        prior_index=dict(path=str(args.baseline.resolve()), sha256=BASELINE_SHA, qualified_sequences=26),
        common_source_model_binding=common_binding,
        producer=PRODUCER, readback_task=args.readback_task, numerical_tasks=args.numerical_tasks,
        production_recipe_SHA256=summary['production_recipe_SHA256'],
        full_scoped_qualified_sequences=46, full_scoped_qualified_sequence_ids=sorted(rows),
        full_scoped_qualified_events=events, full_scoped_qualified_labels=labels,
        factor_qualified_sequences=46, factor_qualified_rows=factor_rows,
        rows=[rows[s] for s in sorted(rows)],
    )
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    assert json.loads(args.output.read_bytes()) == result


if __name__ == '__main__':
    main()
