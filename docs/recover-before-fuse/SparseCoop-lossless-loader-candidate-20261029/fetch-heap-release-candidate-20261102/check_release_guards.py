"""Mock/denied-API release checks only. No real approval or task dispatch."""
from pathlib import Path
import ast
import builtins
import copy
import datetime
import importlib.util
import json
import runpy
import sys
import tempfile


def main():
    root = Path(__file__).absolute().parent
    sys.path.insert(0, str(root))
    prep = json.loads((root / 'held-gc-package-preparation.json').read_bytes())
    modules = {}
    authority_nodes = []
    for name in ['publish_gc_control_once.py', 'dispatch_gc_control_once.py', 'collect_gc_outputs.py']:
        spec = importlib.util.spec_from_file_location('software_' + name[:-3], root / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
        node = next(n for n in ast.parse((root / name).read_bytes()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'validate_heap_authority')
        authority_nodes.append(ast.dump(node, include_attributes=False))
    assert len(set(authority_nodes)) == 1
    grant = dict(scope='SparseCoop_original64_batch_heap_fetch_control_once', human_approved=True,
                 publication_once=True, CPU_GC_worker_control_once=True, CPU_heap_fetch_control_once=True,
                 maximum_CPU_control_attempts=1, automatic_retry=False,
                 new_native_model_retry_authorized=False, full_training_authorized=False,
                 package_sha256=prep['asset']['sha256'], package_bytes=prep['asset']['bytes'],
                 destination='http://10.100.34.118:8081')
    checks = ['publisher dispatcher collector have identical explicit CPU-only authority checks']
    mutations = [('scope', 'wrong'), ('human_approved', False), ('publication_once', False),
                 ('CPU_GC_worker_control_once', False), ('CPU_heap_fetch_control_once', False),
                 ('maximum_CPU_control_attempts', 2), ('maximum_CPU_control_attempts', True),
                 ('automatic_retry', True), ('new_native_model_retry_authorized', True),
                 ('full_training_authorized', True), ('package_sha256', '0' * 64),
                 ('package_bytes', 1), ('destination', 'http://other.invalid')]
    for name, module in modules.items():
        module.validate_heap_authority(grant)
        checks.append(name + ':pure synthetic authority positive, not actual approval')
        for key, value in mutations:
            changed = dict(grant)
            changed[key] = value
            try:
                module.validate_heap_authority(changed)
            except AssertionError:
                pass
            else:
                raise AssertionError('unsafe authority accepted ' + name + ':' + key)
        checks.append(name + ':13 altered authority cases rejected')
    dispatch = modules['dispatch_gc_control_once.py']
    assert dispatch.PARENT == '49b7ee412456475d9514b7f78ccbada6'
    now = datetime.datetime.now(datetime.timezone.utc)
    workers = [dict(id=name, task=None, last_activity_time=now.isoformat(),
                    queues=[dict(id=dispatch.Q8 if name == dispatch.WORKER else dispatch.Q4)])
               for name in sorted(dispatch.EXPECTED)]
    dispatch.worker_gate(workers, now)
    checks.append('fresh all-three physical worker views and exact queue pass')
    for index in range(3):
        changed = copy.deepcopy(workers)
        changed[index]['task'] = {'id': 'preserve-existing'}
        try:
            dispatch.worker_gate(changed, now)
        except AssertionError:
            pass
        else:
            raise AssertionError('physical overlap accepted')
        checks.append('reject active overlapping alias ' + str(index))
    cases = []
    cases.append(('missing physical alias', workers[:-1]))
    cases.append(('unexpected alias', workers + [dict(id='ubuntu26-2:gpu8', task=None)]))
    for delta in [-181, 1]:
        changed = copy.deepcopy(workers)
        changed[0]['last_activity_time'] = (now + datetime.timedelta(seconds=delta)).isoformat()
        cases.append(('stale/future evidence ' + str(delta), changed))
    changed = copy.deepcopy(workers)
    changed.append(dict(id='unintended-consumer', queues=[dict(id=dispatch.Q8)]))
    cases.append(('unintended queue consumer', changed))
    for label, rows in cases:
        try:
            dispatch.worker_gate(rows, now)
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid worker evidence accepted ' + label)
        checks.append('reject ' + label)

    # Execute only negative CLI branches with ClearML imports explicitly denied.
    original_import = builtins.__import__
    denied = []
    def no_clearml(name, *args, **kwargs):
        if name == 'clearml' or name.startswith('clearml.'):
            denied.append(name)
            raise AssertionError('real experiment API import forbidden in software controls')
        return original_import(name, *args, **kwargs)
    for name, flag in [('publish_gc_control_once.py', '--explicit-package-publication-approved'),
                       ('dispatch_gc_control_once.py', '--explicit-CPU-GC-worker-once-approved')]:
        for mode in ['no_flag', 'missing_authority', 'wrong_scope']:
            folder = Path(tempfile.mkdtemp(prefix='release-guard-', dir=root))
            script = folder / name
            script.write_bytes((root / name).read_bytes())
            if mode == 'wrong_scope':
                bad = dict(grant, scope='not-this-control')
                (folder / 'specific-gc-control-authorization.json').write_text(json.dumps(bad))
            sys.argv = [str(script)] + ([] if mode == 'no_flag' else [flag])
            builtins.__import__ = no_clearml
            try:
                try:
                    runpy.run_path(str(script), run_name='__main__')
                except (RuntimeError, FileNotFoundError, AssertionError):
                    pass
                else:
                    raise AssertionError('negative main branch unexpectedly completed')
            finally:
                builtins.__import__ = original_import
            assert not denied
            assert not any((folder / marker).exists() for marker in
                           ['gc-publication-once.json', 'gc-execution-once.json'])
            assert not list(folder.glob('*.lock'))
            checks.append(name + ':' + mode + ' stops before API and once markers')
    collector = modules['collect_gc_outputs.py']
    proof = {'synthetic': True}
    summary = dict(gc_worker_pipeline_control_qualified=True, heap_fetch_pipeline_control_qualified=True,
                   gc_control_report_SHA256='report', gc_control_package_SHA256='package',
                   independent_directory_scope=proof,
                   **{k: False for k in ['eight_card_runtime_qualified', 'native_model_execution_started',
                                         'original192worker_model_qualified', 'memory_benefit_proven',
                                         'OOM_fixed', 'full_training_admitted',
                                         'independent_numeric_acceptance', 'teacher_modified']})
    collector.validate_registered_join(summary, {'passed': True}, 'report', 'package', proof)
    checks.append('registered-source joined CPU result positive synthetic only')
    for key, value in [('heap_fetch_pipeline_control_qualified', False),
                       ('gc_control_package_SHA256', 'wrong'), ('gc_control_report_SHA256', 'wrong'),
                       ('eight_card_runtime_qualified', True), ('full_training_admitted', True),
                       ('OOM_fixed', True), ('memory_benefit_proven', True)]:
        changed = dict(summary)
        changed[key] = value
        try:
            collector.validate_registered_join(changed, {'passed': True}, 'report', 'package', proof)
        except AssertionError:
            pass
        else:
            raise AssertionError('unproved scope/source accepted ' + key)
        checks.append('registered join rejects ' + key)
    assert not any((root / n).exists() for n in ['gc-publication-once.json', 'gc-execution-once.json'])
    result = dict(kind='heap_release_publication_dispatch_collection_software_controls',
                  checks=checks, grouped_check_count=len(checks), authority_negative_cases=39,
                  real_ClearML_API_imports=0, actual_Task_creations=0, actual_publications=0,
                  actual_CPU_pipeline_or_model_executions=0, synthetic_authority_not_execution_grant=True)
    (root / 'release-software-controls.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
