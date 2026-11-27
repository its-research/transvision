"""CPU4 source routing and derived-join registration candidate.

This module performs no ClearML writes. Core integration is supplied as a
separate patch for review. Existing legacy registrations remain immutable.
"""
from pathlib import Path
import copy
import hashlib
import json
import os
import re
from tempfile import NamedTemporaryFile

from cpu4_join_candidate import (CONTROL_WORKER_SHA, PRODUCTION_ENTRY_SHA,
    INSPECTOR_SHA, UNITS, configured_routes, derive_cpu4_join, validate_config)

ROOT = Path(__file__).resolve().parent


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def selected_config(config, selected):
    result = copy.deepcopy(config)
    result['selected_units'] = selected
    result['units'] = {str(n): result['units'][str(n)] for n in selected}
    tasks = {tid for row in result['units'].values() for tid in row['routes'].values()}
    result['tasks'] = {tid: result['tasks'][tid] for tid in tasks}
    validate_config(result, selected, (ROOT / 'production_entry.py').read_text())
    return json.loads(canonical(result))


def load_config():
    path = ROOT / 'cutover-tasks.json'
    if not path.exists():
        return None
    cutover = json.loads(path.read_bytes())
    build = json.loads((ROOT / 'cpu4-batches.json').read_bytes())
    assert cutover['goal_remains_paused'] is True
    validator = (ROOT / 'production_entry.py').read_text()
    assert digest(validator.encode()) == PRODUCTION_ENTRY_SHA
    config = dict(kind='V2V_CPU4_strict_join_sources_v1', selected_units=[], units={}, tasks={},
                  production_entry_sha256=PRODUCTION_ENTRY_SHA, inspector_sha256=INSPECTOR_SHA)
    for entry in cutover['batches']:
        compiled, = [b for b in build['batches'] if b['parent'] == entry['parent']]
        assert compiled['units'] == entry['units'] and compiled['source_sha256'] == entry['source_sha256']
        assert compiled['qualification_ref'] == entry['qualification_ref']
        assert compiled['payload_sources']['production_entry.py'] == PRODUCTION_ENTRY_SHA
        assert re.fullmatch('[0-9a-f]{32}', entry['task']) and entry['task'] not in config['tasks']
        config['tasks'][entry['task']] = entry['source_sha256']
        q = dict(entry['qualification_ref'], worker_source_sha256=CONTROL_WORKER_SHA)
        pins = {name: compiled['payload_sources'][name] for name in ('parallel_fresh_state.py', 'parallel_qualified_linux_entry.py')}
        if 'qualification' in config:
            assert config['qualification'] == q and config['parallel_sources'] == pins
        else:
            config.update(qualification=q, parallel_sources=pins)
        assert digest(json.dumps(compiled['fresh_route']).encode()) == compiled['fresh_route_sha256']
        for n in entry['units']:
            assert type(n) is int and n in UNITS and str(n) not in config['units']
            kinds = ('fresh_state', 'causal', 'conditional_action_search') if n == 14 else ('fresh_state',)
            config['units'][str(n)] = dict(routes={kind: entry['task'] for kind in kinds},
                                           runtime_route_sha256=compiled['fresh_route_sha256'])
    restart = ROOT/'unit77-fresh-restart.json'
    if restart.exists():
        replacement = json.loads(restart.read_bytes())
        old = config['units']['77']['routes']['fresh_state']
        assert replacement['unit']==77 and replacement['parent']==old
        assert config['tasks'][old]==replacement['parent_sha256']
        assert replacement['task'] not in config['tasks']
        config['tasks'][replacement['task']]=replacement['source_sha256']
        config['units']['77']['routes']['fresh_state']=replacement['task']
    config['selected_units'] = sorted(map(int, config['units']))
    validate_config(config, config['selected_units'], validator)
    return json.loads(canonical(config))


def route(base, unit):
    config = load_config()
    return base if config is None else configured_routes(base, unit, config)


def validate_remote_config(config, api_get):
    q = config['qualification']
    control = api_get(q['task'])
    assert control['status'] == 'completed' and digest(control['script']['diff'].encode()) == q['worker_source_sha256']
    a, = [a for a in control['execution']['artifacts'] if a['key'] == q['key']]
    assert (a['hash'], a['content_size']) == (q['sha256'], q['bytes'])
    for tid, expected in config['tasks'].items():
        task = api_get(tid)
        assert task['id'] == tid and digest(task['script']['diff'].encode()) == expected


def derive_registered_source(original, selected, config, stage_semantic):
    return stage_semantic(derive_cpu4_join(original, selected, selected_config(config, selected),
                                         (ROOT / 'production_entry.py').read_text()))


def registered(root, task):
    return (root / ('strict-cpu4-' + task + '.json')).exists()


def overlay(root, api_get, legacy, parents, stage_semantic, candidate=None):
    """Validate deterministic CPU4 derivations before replacing pending joins."""
    records = {}
    for path in sorted(root.glob('strict-cpu4-*.json')):
        record = json.loads(path.read_bytes())
        assert path.name == 'strict-cpu4-' + record['task'] + '.json'
        assert record['task'] not in records
        records[record['task']] = record
    if candidate is not None:
        if candidate['task'] in records:
            assert records[candidate['task']] == candidate
        records[candidate['task']] = candidate
    output = {tid: batch for tid, batch in legacy.items() if tid not in records}
    claimed = set()
    for child, record in records.items():
        assert record['kind'] == 'V2V_CPU4_strict_join_registration_v1'
        parent_id = record['parent']
        members, pin = parents[parent_id]
        parent = api_get(parent_id)
        assert parent['status'] == 'created' and digest(parent['script']['diff'].encode()) == pin == record['parent_sha256']
        units = record['units']
        assert units and units == [n for n in members if n in units] and len(set(units)) == len(units)
        assert set(units) <= UNITS and claimed.isdisjoint(units)
        config = record['config']
        validate_config(config, units, (ROOT / 'production_entry.py').read_text())
        assert digest(canonical(config)) == record['config_sha256']
        validate_remote_config(config, api_get)
        expected = derive_registered_source(parent['script']['diff'], units, config, stage_semantic)
        task = api_get(child)
        assert child != parent_id and task['parent'] == parent_id and task['project'] == parent['project']
        assert task['script']['diff'] == expected and digest(expected.encode()) == record['source_sha256']
        assert task['script']['requirements'] == parent['script']['requirements'] and task['container'] == parent['container']
        for old, (old_units, _) in list(output.items()):
            if set(old_units).intersection(units):
                assert 53 not in old_units
                assert api_get(old)['status'] == 'created', ('Cannot replace an active or completed join', old)
                del output[old]
        output[child] = (units, record['source_sha256'])
        claimed.update(units)
    return output


def register(root, record, api_get, legacy, parents, stage_semantic):
    overlay(root, api_get, legacy, parents, stage_semantic, candidate=record)
    destination = root / ('strict-cpu4-' + record['task'] + '.json')
    payload = canonical(record)
    with NamedTemporaryFile(dir=root, prefix='.strict-cpu4-') as temporary:
        temporary.write(payload); temporary.flush(); os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, destination)
        except FileExistsError:
            assert destination.read_bytes() == payload
    assert destination.read_bytes() == payload


def make_record(parent, parent_sha, child, source_sha, units, config):
    selection = selected_config(config, units)
    return dict(kind='V2V_CPU4_strict_join_registration_v1', parent=parent, parent_sha256=parent_sha,
                task=child, source_sha256=source_sha, units=units, config=selection,
                config_sha256=digest(canonical(selection)))
