"""Verify the saved full-reader result against its original source records.

This reads small receipts and source code only. It neither repeats the group
scan nor substitutes format/source qualification for teacher numerical checks.
"""
from pathlib import Path
import ast
from collections import Counter
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
OUT = HERE / 'full46-groups-readback-20261029'
SOURCE = Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-priority-export-consumer-v1-20261005/source/transvision/models/event_track_v2x')


def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def load(path):
    return json.loads(Path(path).read_bytes())


def main():
    assert not (OUT / 'failure-preserved.json').exists()
    destination = OUT / 'report-readback-and-coverage.json'
    assert not destination.exists()
    report = load(OUT / 'complete-readback.json')
    binding = load(OUT / 'binding.json')
    progress = [json.loads(line) for line in (OUT / 'sequence-progress.jsonl').read_text().splitlines()]
    preflight_path = HERE / 'local-source-preflight/preflight.json'
    preflight = load(preflight_path)
    readiness = load(HERE / 'candidate-readiness.json')
    assert ref(preflight_path) == readiness['local_source_preflight']
    assert report['binding'] == binding
    assert binding['source_preflight_sha256'] == ref(preflight_path)['sha256']
    assert binding['entry_sha256'] == ref(HERE / 'audit_preserved_groups_once.py')['sha256']
    trainer_path = SOURCE / 'exclusive_allocation_training.py'
    policy_path = SOURCE / 'allocation_policy.py'
    assert binding['trainer_sha256'] == ref(trainer_path)['sha256'] == 'e61f2803d3e50e85c409659821e3395a38f2c7aadae8d831efb377b335610adf'
    assert binding['policy_sha256'] == ref(policy_path)['sha256'] == 'a42ad263cc5d9d4c57a9a78fe104d8e668da1a08c77dfb8a41c84622c7ca2607'
    nodes = [node for node in ast.parse(trainer_path.read_bytes()).body
             if isinstance(node, ast.FunctionDef) and node.name in ('groups', '_validate_group')]
    assert len(nodes) == 2
    frozen_AST = ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)
    assert hashlib.sha256(frozen_AST.encode()).hexdigest() == binding['frozen_reader_AST_sha256']
    policy_nodes = ast.parse(policy_path.read_bytes()).body
    features = next(ast.literal_eval(node.value) for node in policy_nodes if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'FEATURES' for target in node.targets))
    assert list(features) == binding['feature_names'] and len(features) == 18
    assert progress == report['sequences']
    expected = {row['sequence_id']: row for row in preflight['rows']}
    actual = {row['sequence_id']: row for row in progress}
    assert len(progress) == len(actual) == len(expected) == 46
    assert actual.keys() == expected.keys()
    receipt_refs = []
    for sid, row in actual.items():
        original = expected[sid]
        assert all(row[key] == original[key] for key in ('source_task', 'groups', 'labels'))
        assert row['sha256'] == original['groups_sha256'] and row['bytes'] == original['groups_bytes']
        assert Path(original['groups_path']).stat().st_size == row['bytes']
        receipt = ref(original['serialization_receipt'])
        assert receipt['sha256'] == original['serialization_receipt_sha256']
        receipt_refs.append(receipt)
        assert row['full_SHA_before_and_after_passed'] and row['all_groups_original_reader_passed']
        assert row['wall_seconds'] > 0 and row['CPU_seconds'] >= 0
    totals = {key: sum(row[key] for row in progress) for key in ('groups', 'labels', 'bytes')}
    assert totals == {key: report[key] for key in totals}
    assert totals == dict(groups=1004381, labels=5560061, bytes=1372565166)
    sources = dict(Counter(row['source_task'] for row in progress))
    assert sources == readiness['expected_cohort_only']['production_source_counts']
    ordered = sorted(actual, key=lambda sid: hashlib.sha256(('priority-holdout-v1:' + sid).encode()).hexdigest())
    holdout = set(ordered[:len(ordered)//5])
    fit = set(ordered) - holdout
    assert fit == set(preflight['fit_sequences']) and holdout == set(preflight['holdout_sequences'])
    splits = {name: dict(sequences=len(sids), groups=sum(actual[s]['groups'] for s in sids),
                        labels=sum(actual[s]['labels'] for s in sids))
              for name, sids in [('fit', fit), ('holdout', holdout)]}
    assert splits == report['original_fit_holdout_partition']
    assert report['full_SHA_and_frozen_reader_passed'] and report['source_representation_only']
    assert not any(report[key] for key in ('teacher_targets_recomputed', 'full46_teacher_numerical_acceptance',
                                         'priority_training_admitted', 'model_or_optimizer_executed',
                                         'Linux_runtime_admitted', 'failed_projection_retry_executed',
                                         'new_qualified_sequences', 'formal_isolated_timing_measurement'))
    assert not any(binding[key] for key in ('torch_imported', 'resource_limits_added',
                                          'model_or_oracle_executed', 'scientific_acceptance'))
    started = datetime.datetime.fromisoformat(report['started_at'])
    ended = datetime.datetime.fromisoformat(report['completed_at'])
    assert started.tzinfo and ended.tzinfo
    assert abs((ended-started).total_seconds() - report['wall_seconds']) < 0.01
    result = dict(
        kind='all46_preserved_groups_source_format_result_readback_v1',
        at=datetime.datetime.now().astimezone().isoformat(),
        full_group_scan=ref(OUT / 'complete-readback.json'), binding=ref(OUT / 'binding.json'),
        progress=ref(OUT / 'sequence-progress.jsonl'), entry=ref(HERE / 'audit_preserved_groups_once.py'),
        result_reader=ref(__file__), preflight=ref(preflight_path),
        frozen_trainer=ref(trainer_path), frozen_policy=ref(policy_path),
        original_serialization_receipts=receipt_refs, sequence_count=46,
        totals=totals, production_source_counts=sources, original_split=splits,
        source_scan_started_at=report['started_at'], source_scan_completed_at=report['completed_at'],
        source_scan_wall_seconds=report['wall_seconds'], source_scan_CPU_seconds=report['CPU_seconds'],
        source_scan_peak_RSS_bytes=report['peak_RSS_bytes'],
        all_saved_reports_full_SHA_readback=True, sequence_coverage_and_counts_match=True,
        frozen_reader_and_original_source_bindings_match=True, original_group_scan_repeated=False,
        source_representation_only=True, teacher_targets_recomputed=False,
        full46_teacher_numerical_acceptance=False, priority_training_admitted=False,
        Linux_runtime_admitted=False, new_qualified_sequences=0,
        publication_or_transfer_started=False, model_or_optimizer_executed=False,
        historical_projection_failure_and_retry_gate_retained=True,
        next_gate='Complete 45 current independent reports plus preserved0087, bind every sequence label count, then original full teacher/export/runtime admission.'
    )
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    assert load(destination) == result
    print(json.dumps(dict(report=ref(destination), sequences=46, totals=totals,
                          wall_seconds=report['wall_seconds'], CPU_seconds=report['CPU_seconds'],
                          numerical_acceptance=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
