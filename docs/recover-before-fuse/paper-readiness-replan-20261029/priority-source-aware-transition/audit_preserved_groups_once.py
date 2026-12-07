"""Read all existing groups through the unchanged frozen training shard reader.

This is a source/format audit. It never recomputes teacher targets, trains a
model, admits a partial teacher, copies group payloads, or contacts a worker.
"""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import platform
import resource
import sys
import time
import traceback

import numpy as np

import prepare_source_bound_priority_index as transition

HERE = Path(__file__).resolve().parent
SOURCE = Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-priority-export-consumer-v1-20261005/source/transvision/models/event_track_v2x')
TRAINER_SHA = 'e61f2803d3e50e85c409659821e3395a38f2c7aadae8d831efb377b335610adf'
POLICY_SHA = 'a42ad263cc5d9d4c57a9a78fe104d8e668da1a08c77dfb8a41c84622c7ca2607'


def contained_file(root, relative):
    assert Path(relative).name == relative and relative == 'groups.jsonl'
    return transition.ordinary(Path(root) / relative)


def main():
    assert not sys.flags.optimize and sys.platform == 'darwin'
    assert len(sys.argv) == 2
    output = transition.ordinary(sys.argv[1])
    assert output.is_relative_to(transition.BASE) and not output.exists()
    manifest = HERE / 'local-source-preflight/preflight.json'
    readiness = json.loads((HERE / 'candidate-readiness.json').read_bytes())
    assert transition.check_ref(readiness['local_source_preflight']) == manifest
    source = manifest.read_bytes()
    source_sha = hashlib.sha256(source).hexdigest()
    data = json.loads(source)
    assert data['source_pins_sha256'] == transition.PIN_SHA
    assert transition.sha(SOURCE / 'exclusive_allocation_training.py') == TRAINER_SHA
    assert transition.sha(SOURCE / 'allocation_policy.py') == POLICY_SHA
    parsed = ast.parse((SOURCE / 'exclusive_allocation_training.py').read_bytes())
    nodes = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in ('_validate_group', 'groups')]
    assert {n.name for n in nodes} == {'_validate_group', 'groups'} and len(nodes) == 2
    policy = ast.parse((SOURCE / 'allocation_policy.py').read_bytes())
    features = next(ast.literal_eval(n.value) for n in policy.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'FEATURES' for t in n.targets))
    assert len(features) == 18
    namespace = dict(np=np, json=json, FEATURES=features, contained_file=contained_file, sha_file=transition.sha)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), '<unchanged-frozen-shard-reader>', 'exec'), namespace)
    output.mkdir()
    started = datetime.datetime.now().astimezone()
    start = time.monotonic()
    cpu = time.process_time()
    binding = dict(at=started.isoformat(), scope='Full existing group bytes and original shard format validation only',
                   source_preflight_path=str(manifest), source_preflight_sha256=source_sha,
                   entry_sha256=transition.sha(__file__), trainer_sha256=TRAINER_SHA, policy_sha256=POLICY_SHA,
                   frozen_reader_AST_sha256=hashlib.sha256(ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False).encode()).hexdigest(),
                   feature_names=features, python=platform.python_version(), numpy=np.__version__,
                   torch_imported='torch' in sys.modules, resource_limits_added=False,
                   model_or_oracle_executed=False, scientific_acceptance=False)
    transition.save(output / 'binding.json', binding)
    results = []
    try:
        for row in data['rows']:
            before = time.monotonic()
            before_cpu = time.process_time()
            path = transition.ordinary(row['groups_path'])
            assert path.stat().st_size == row['groups_bytes']
            assert transition.sha(row['serialization_receipt']) == row['serialization_receipt_sha256']
            # Only adapt field names for the frozen reader's existing shard
            # record schema. The data file and function bodies are unchanged.
            shard = dict(path=path.name, sha256=row['groups_sha256'], groups=row['groups'], rows=row['labels'])
            groups = labels = 0
            for x, y in namespace['groups'](path.parent, shard):
                groups += 1
                labels += len(y)
            assert groups == row['groups'] and labels == row['labels']
            assert path.stat().st_size == row['groups_bytes']
            result = dict(sequence_id=row['sequence_id'], source_task=row['source_task'],
                          groups=groups, labels=labels, bytes=row['groups_bytes'], sha256=row['groups_sha256'],
                          full_SHA_before_and_after_passed=True, all_groups_original_reader_passed=True,
                          wall_seconds=time.monotonic()-before, CPU_seconds=time.process_time()-before_cpu)
            results.append(result)
            with (output / 'sequence-progress.jsonl').open('ab') as stream:
                stream.write((json.dumps(result) + '\n').encode())
            print(json.dumps({'sequence': row['sequence_id'], 'complete': len(results), 'total': 46,
                              'groups': groups, 'labels': labels, 'wall_seconds': result['wall_seconds']}), flush=True)
        expected = data['expected_only']
        assert len(results) == len({r['sequence_id'] for r in results}) == expected['sequences'] == 46
        assert sum(r['groups'] for r in results) == expected['groups']
        assert sum(r['labels'] for r in results) == expected['labels']
        assert sum(r['bytes'] for r in results) == data['existing_group_bytes']
        assert transition.sha(manifest) == source_sha
        assert transition.sha(SOURCE / 'exclusive_allocation_training.py') == TRAINER_SHA
        assert transition.sha(SOURCE / 'allocation_policy.py') == POLICY_SHA
        fit = set(data['fit_sequences'])
        holdout = set(data['holdout_sequences'])
        split = {name: dict(sequences=len(sids), groups=sum(r['groups'] for r in results if r['sequence_id'] in sids),
                            labels=sum(r['labels'] for r in results if r['sequence_id'] in sids))
                 for name, sids in [('fit', fit), ('holdout', holdout)]}
        assert fit.isdisjoint(holdout) and fit | holdout == {r['sequence_id'] for r in results}
        assert split['fit']['labels'] == 4575986 and split['holdout']['labels'] == 984075
        report = dict(kind='all46_preserved_priority_groups_full_source_format_audit_v1',
                      started_at=started.isoformat(), completed_at=datetime.datetime.now().astimezone().isoformat(),
                      wall_seconds=time.monotonic()-start, CPU_seconds=time.process_time()-cpu,
                      peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      binding=binding, sequences=results, groups=sum(r['groups'] for r in results),
                      labels=sum(r['labels'] for r in results), bytes=sum(r['bytes'] for r in results),
                      original_fit_holdout_partition=split, full_SHA_and_frozen_reader_passed=True,
                      source_representation_only=True, teacher_targets_recomputed=False,
                      full46_teacher_numerical_acceptance=False, priority_training_admitted=False,
                      model_or_optimizer_executed=False, Linux_runtime_admitted=False,
                      no_large_payload_copy=True, failed_projection_retry_executed=False,
                      new_qualified_sequences=0, formal_isolated_timing_measurement=False)
        transition.save(output / 'complete-readback.json', report)
        print(json.dumps({k: v for k, v in report.items() if k not in ('binding', 'sequences')}), flush=True)
    except BaseException as exc:
        transition.save(output / 'failure-preserved.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
                        type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(),
                        completed_sequences=len(results), automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
