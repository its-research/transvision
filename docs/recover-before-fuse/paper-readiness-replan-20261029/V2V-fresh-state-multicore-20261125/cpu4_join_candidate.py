"""Deterministic, separately registered CPU4 source adapter for frozen joins.

This module has no network or dispatch entrypoint. It retains ORIGINAL_JOIN and
the existing non-CPU4 checks verbatim. Its outputs require a new registration;
they must never be passed off as the existing strict-subset source transform.
"""
import ast
import hashlib
import json
import re
import sys

if sys.flags.optimize or not __debug__:
    raise RuntimeError('CPU4 join derivation requires enabled verification assertions')

UNITS = {5, 14, 23, 32, 41, 50, 59, 68, 77}
ORIGINAL_JOIN_SHA = "c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc"
INSPECTOR_SHA = "ae6c868b916acdee0c64ce2a41bbc8323bad1214cff182c267790914f4c3492a"
CONTROL_TASK = "f7a17ab3dc4847189c1829f815079da3"
CONTROL_WORKER_SHA = "3f436fb0d5d634ca71dd2169753ee3b2d47dfd8029d0d77d215899bcfc18f2ff"
PRODUCTION_ENTRY_SHA = "1b1caec8b961eeed7c2ba837060ee5d8f6828a9a19717b3cdcd8388cd3c27b5d"
OLD_TASKS = {"28732877488d49f1826393189f893987", "663ee16c68c6493c8ba58ba3a5a986ac", "14924d7edee047239564758315bda397"}


def digest(body):
    return hashlib.sha256(body).hexdigest()


def constants(source):
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                result[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return result


def validate_config(config, selected, validator_source):
    assert config['kind'] == 'V2V_CPU4_strict_join_sources_v1'
    assert selected and len(selected) == len(set(selected)) and set(selected) <= UNITS
    assert config['selected_units'] == selected
    assert set(config['units']) == {str(n) for n in selected}
    assert digest(validator_source.encode()) == config['production_entry_sha256'] == PRODUCTION_ENTRY_SHA
    v = constants(validator_source)
    assert v['CONTROL_TASK'] == CONTROL_TASK and v['CONTROL_WORKER_SHA'] == CONTROL_WORKER_SHA
    assert config['parallel_sources'] == v['SOURCES']
    q = config['qualification']
    assert set(q) == {'task', 'key', 'bytes', 'sha256', 'worker_source_sha256'}
    assert q['task'] == CONTROL_TASK and q['key'] == 'cpu4-full-unit0-qualification'
    assert q['worker_source_sha256'] == CONTROL_WORKER_SHA
    assert type(q['bytes']) is int and 0 < q['bytes'] <= 1048576
    assert re.fullmatch('[0-9a-f]{64}', q['sha256'])
    used = set()
    for n in selected:
        row = config['units'][str(n)]
        assert set(row) == {'routes', 'runtime_route_sha256'}
        assert re.fullmatch('[0-9a-f]{64}', row['runtime_route_sha256'])
        assert set(row['routes']) == ({'fresh_state', 'causal', 'conditional_action_search'} if n == 14 else {'fresh_state'})
        assert len(set(row['routes'].values())) == 1
        used.update(row['routes'].values())
    assert used == set(config['tasks']) and used.isdisjoint(OLD_TASKS)
    for tid, pin in config['tasks'].items():
        assert re.fullmatch('[0-9a-f]{32}', tid) and re.fullmatch('[0-9a-f]{64}', pin)
    assert config['inspector_sha256'] == INSPECTOR_SHA


HELPERS = '''
def cpu4_join_prepare(root, lookup):
    import importlib.util
    q=CPU4_CONFIG['qualification']
    control=lookup(q['task'])
    assert str(control.status)=='completed'
    assert hashlib.sha256(control.data.script.diff.encode()).hexdigest()==q['worker_source_sha256']
    p=root/'cpu4-qualified-control.json'
    download_registered({k:q[k] for k in ('task','key','bytes','sha256')},p)
    proof=json.loads(p.read_bytes())
    validator=root/'cpu4-production-validator.py'
    validator.write_text(CPU4_VALIDATOR_SOURCE)
    assert sha(validator)==CPU4_CONFIG['production_entry_sha256']
    sp=importlib.util.spec_from_file_location('strict_join_cpu4_production_validator',validator)
    v=importlib.util.module_from_spec(sp);sp.loader.exec_module(v)
    assert v.CONTROL_TASK==q['task'] and v.CONTROL_WORKER_SHA==q['worker_source_sha256']
    assert v.SOURCES==CPU4_CONFIG['parallel_sources']
    signature=v.validate_control(proof,CPU4_CONFIG['inspector_sha256'])
    for tid,pin in CPU4_CONFIG['tasks'].items():
        assert hashlib.sha256(lookup(tid).data.script.diff.encode()).hexdigest()==pin
    return v,signature

def cpu4_bind_fresh(n,b,report,ref,routes,database_sha,context):
    v,signature=context
    cfg=CPU4_CONFIG['units'][str(n)]
    assert ref['task']==routes['fresh_state']==cfg['routes']['fresh_state']
    assert b['unit']==n and b['kind']=='fresh_state' and b['database_sha256']==database_sha
    assert b['entry_sha256']==CPU4_CONFIG['production_entry_sha256']
    assert b['runtime_route_sha256']==cfg['runtime_route_sha256']
    assert b['qualified_parallel_entry_sha256']==CPU4_CONFIG['parallel_sources']['parallel_qualified_linux_entry.py']
    assert b['parallel_engine_sha256']==CPU4_CONFIG['parallel_sources']['parallel_fresh_state.py']
    assert b['original_qualified_linux_entry_sha256']==FRESH_LINUX_CODE
    assert (b['original_source_sha256'],b['qualified_candidate_sha256'],b['qualification_readback_sha256'],b['reference_qualified_entry_sha256'])==FRESH_PINS
    assert b['runtime_adapter']=='Linux_qualified_CPU4_production_wrapper_v1'
    assert b['requested_cpu_processes']==4 and b['NumPy']=='1.26.4'
    assert b['original_checker_replaced'] is False and b['resource_settings_changed'] is True
    assert b['parallel_qualification_required'] is True and b['parallel_qualification']==CPU4_CONFIG['qualification']
    assert report['binding']==b and report['CPU4_production_qualification_gate_passed'] is True
    assert report['thread_settings_unchanged'] is True
    assert report['result']['database_sha256']==database_sha
    assert report['result']['stored_states_and_chosen_outputs_checked'] is True
    assert report['result']['atol']==report['result']['rtol']==1e-8
    assert v.blas_signature(b['BLAS'])==signature
    v.validate_execution(report['parallel_execution'],report['result'],CPU4_CONFIG['inspector_sha256'],signature)
'''


def replace_once(source, before, after):
    assert source.count(before) == 1, before[:120]
    return source.replace(before, after)


def derive_cpu4_join(original, selected, config, validator_source):
    """Transform a pinned parent/subset source; caller binds its input SHA."""
    validate_config(config, selected, validator_source)
    # Persisted registration JSON may reorder object keys. Normalize before
    # embedding so a registered source is exactly reproducible on readback.
    config = json.loads(json.dumps(config, sort_keys=True))
    c = constants(original)
    assert digest(c['ORIGINAL_JOIN'].encode()) == ORIGINAL_JOIN_SHA
    members = [s['unit'] for s in c['SPECS']]
    assert selected == [n for n in members if n in selected]
    assignment, = [n for n in ast.parse(original).body if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'SPECS']
    assert assignment.lineno == assignment.end_lineno
    lines = original.splitlines(keepends=True)
    lines[assignment.lineno - 1] = 'SPECS=' + repr([s for s in c['SPECS'] if s['unit'] in selected]) + '\n'
    source = ''.join(lines)
    source = replace_once(source, '    j.require_complete_qualification()\n',
        '    j.require_complete_qualification()\n    cpu4_context=cpu4_join_prepare(root,lookup)\n')
    marker = "        missing=[name for name,tid in routes.items() if 'unit%d-independent-%s'%(n,name) not in lookup(tid).artifacts]"
    source = replace_once(source, marker,
        "        routes.update(CPU4_CONFIG['units'][str(n)]['routes'])\n" + marker)
    marker = "                def bind_kind(kind,b):\n"
    source = replace_once(source, marker, marker +
        "                    if kind=='fresh_state':\n"
        "                        cpu4_bind_fresh(n,b,j.read(refs[kind]),refs[kind],routes,r['database']['sha256'],cpu4_context)\n"
        "                        return\n")
    source = 'CPU4_CONFIG=' + repr(config) + '\nCPU4_VALIDATOR_SOURCE=' + repr(validator_source) + '\n' + HELPERS + '\n' + source
    compile(source, 'cpu4-strict-join-candidate.py', 'exec')
    assert constants(source)['ORIGINAL_JOIN'] == c['ORIGINAL_JOIN']
    return source


def configured_routes(base, unit, config):
    """Readiness routing; the real join also authenticates every source SHA."""
    result = dict(base)
    if str(unit) in config['units']:
        result.update(config['units'][str(unit)]['routes'])
    return result
