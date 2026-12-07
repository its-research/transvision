"""Pure candidate gate; no SDK, dispatch, file writes, or authorization claims.

The actual Task has the supplement source identity. It must never be presented
as a Task whose entire script equals the embedded original probe.
"""
import ast
import datetime
import hashlib
import json

SUPPLEMENT_SHA = '8aecfecc56fdb61e8c396243293ac860372ce2113d2e8d63a0ec857d920bd520'
PROBE_SHA = '2f4c9c52b6431386c5b3239de849b54d7a58aef3ba9ed88d1f707510fa4c1342'
COLLECTOR_SHA = '908d88393abb9615e36a8c9bec8ef591ffbc68c0a13b286db0fe1df8d84ecf4a'
MANIFEST_SHA = '3ca04146e350d575cca17bb7b6d391b21e561e61e7b3a787dc90157f6472e31c'


def original_resource_predicates(collector_source, raw):
    assert hashlib.sha256(collector_source).hexdigest() == COLLECTOR_SHA
    tree = ast.parse(collector_source)
    sets_node = next(n for n in tree.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'SETS' for t in n.targets))
    sets = ast.literal_eval(sets_node.value)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    def assigned(node, name):
        return isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets)
    start = next(i for i, n in enumerate(main.body) if assigned(n, 'r'))
    end = next(i for i, n in enumerate(main.body) if assigned(n, 'out'))
    # Execute the exact original UUID, compute-process, RAM and disk statements.
    block = ast.Module(body=main.body[start:end], type_ignores=[])
    env = dict(json=json, raw=raw, SETS=sets)
    exec(compile(ast.fix_missing_locations(block), '<pinned-original-resource-predicates>', 'exec'), env)
    assert all(env['checks'].values()), env['checks']
    return env['r'], env['checks']


def validate(*, task_id, status, actual_task_source, original_probe_source,
             original_collector_source, manifest_raw, terminal_raw, resource_raw, now):
    assert status == 'completed'
    assert len(task_id) == 32 and all(c in '0123456789abcdef' for c in task_id)
    assert hashlib.sha256(actual_task_source).hexdigest() == SUPPLEMENT_SHA
    assert hashlib.sha256(original_probe_source).hexdigest() == PROBE_SHA
    assert hashlib.sha256(manifest_raw).hexdigest() == MANIFEST_SHA
    manifest = json.loads(manifest_raw)
    terminal = json.loads(terminal_raw)
    assert terminal['task_id'] == task_id
    assert terminal['production_or_independent_attempt_consumed'] is False
    assert terminal['model_forward_executed'] is False
    assert terminal['actual_database_oracles_executed'] is False
    assert terminal['automatic_retry'] is False
    assert terminal['full_route_qualified'] is False
    assert terminal['complete_cold_full_source_preflight_passed'] is True
    assert terminal['all_source_input_files_verified'] == len(manifest['files'])
    assert terminal['original_project_alias_files_verified'] == 7
    assert terminal['delta_manifest_sha256'] == MANIFEST_SHA
    assert terminal['original_resource_probe_SHA256'] == PROBE_SHA
    assert terminal['final_original_resource_probe_executed_once'] is True
    before, after = terminal['native_disk_before'], terminal['native_disk_after']
    assert all(before[k] == after[k] for k in ['root', 'device', 'inode', 'mount'])
    r, checks = original_resource_predicates(original_collector_source, resource_raw)
    sample = datetime.datetime.fromisoformat(r['at'])
    assert now.tzinfo is not None and sample.tzinfo is not None
    age = (now - sample).total_seconds()
    assert 0 <= age < 900, 'Absent, future or stale resource sample'
    return dict(task_id=task_id, actual_task_source_sha256=SUPPLEMENT_SHA,
                embedded_original_probe_sha256=PROBE_SHA,
                original_predicates_source_sha256=COLLECTOR_SHA,
                original_resource_checks=checks, resources=r, sample_age_seconds=age,
                scientific_attempt_consumed=False, full_route_qualified=False,
                no_authorization_or_reservation_granted=True)
