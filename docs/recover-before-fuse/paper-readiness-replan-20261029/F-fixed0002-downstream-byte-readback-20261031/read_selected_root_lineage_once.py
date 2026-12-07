"""Read/check stored integer prefix paths; no factor/state/model recomputation.

Preserves the frozen path checksum helper. This is observational lineage, not
a same-state one-event intervention, GT evaluation or full F acceptance.
"""
from pathlib import Path
import argparse
import ast
import datetime
import hashlib
import json
import sqlite3
import tarfile

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1]
HELPER = DOC/'F-fixed0002-event3-support-enumeration-20261029/audit_support.py'
HELPER_SHA = '1b59d9176dabba0f50bd14647e535fb794e5bf0b7751aad803b75822e570b87e'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ref(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--readback', required=True, type=Path)
    args = parser.parse_args()
    folder = args.readback.absolute()
    assert folder.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    out = folder/'selected-root-lineage.json'
    assert not out.exists()
    proof_path = folder/'source-byte-readback.json'
    proof = json.loads(proof_path.read_bytes())
    assert proof['original_source_files_current_full_SHA_rechecked']
    assert proof['original_off_database_SHA'] == '909cb3e233b13136e4699786801bdb33808f28801b00a3941e7e6d5be1f7cd7b'
    assert sha(HELPER) == HELPER_SHA
    syntax = ast.parse(HELPER.read_text())
    functions = [n for n in syntax.body if isinstance(n, ast.FunctionDef) and n.name in ['canonical', 'digest', 'path']]
    assert len(functions) == 3
    namespace = dict(hashlib=hashlib, json=json)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(HELPER), 'exec'), namespace)
    database = Path(proof['original_database']['path'])
    archive = Path(proof['original_off_archive']['path'])
    before = {str(p): identity(p) for p in [database, archive]}
    for path, pin in [(database, proof['original_database']), (archive, proof['original_off_archive'])]:
        assert not any(p.is_symlink() for p in [path, *path.parents])
        assert ref(path) == pin
    with tarfile.open(archive, 'r:gz') as stream:
        raw = stream.extractfile('rank-2/0002/sequence-0.sqlite').read()
    assert hashlib.sha256(raw).hexdigest() == proof['original_off_database_SHA']
    main_db = sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1', uri=True)
    off_db = sqlite3.connect(':memory:')
    off_db.deserialize(raw)
    del raw
    off_db.execute('PRAGMA query_only=ON')
    result = {}
    for side, db in [('main', main_db), ('off', off_db)]:
        cases = {}
        for event, component in [(2, 34), (3, 39), (3, 38), (4, 40), (5, 40)]:
            audit_path = folder/side/('event%d-audit.json' % event)
            pin = next(r for r in proof['raw_committed_event_payloads'][side] if r['ordinal'] == event)['audit']
            assert ref(audit_path) == pin
            stored = bytes(db.execute('SELECT audit FROM events WHERE ordinal=?', (event,)).fetchone()[0])
            assert stored == audit_path.read_bytes()
            audit = json.loads(stored)
            selected = next(c for c in audit['components'] if c['component'] == component)
            branch = next(b for b in selected['branches'] if b['handle'] == selected['output_handle'])
            roots, digest = namespace['path'](db, component, selected['output_handle'])
            assert digest == selected['output_sha256'] == branch['sha256']
            members = [r[0] for r in db.execute('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (component,))]
            assert len(roots) == selected['indices_count'] and len(members) >= len(roots)
            members = members[:len(roots)]
            global_roots = [members[r] for r in roots]
            cases['event%d-component%d' % (event, component)] = dict(event=event, component=component,
                selected_handle=selected['output_handle'], selected_class_sha256=digest,
                selected_audited_state_sha256=branch['state_sha256'],
                predecessors=selected.get('predecessors'), members=members,
                direct_local_roots=list(roots), direct_global_roots=global_roots,
                integer_depth_parent_root_and_original_hash_chain_checked=True)
        previous = cases['event3-component39']
        following = cases['event4-component40']
        inverse = {g: i for i, g in enumerate(following['members'])}
        assert set(previous['members']) <= set(inverse)
        projection = [following['direct_global_roots'][inverse[g]] for g in previous['members']]
        old4 = cases['event2-component34']['members']
        four_projection = [following['direct_global_roots'][inverse[g]] for g in old4]
        cases['event4_projection_to_event3_component39'] = dict(
            prior_global_roots=previous['direct_global_roots'], selected_event4_global_root_projection=projection,
            exact_prior_selected_history_preserved=projection == previous['direct_global_roots'])
        cases['event4_projection_to_fixed_four_nodes'] = dict(members=old4, direct_global_roots=four_projection)
        result[side] = cases
        db.close()
    for p in [database, archive]:
        assert identity(p) == before[str(p)]
    value = dict(at=datetime.datetime.now().astimezone().isoformat(),
        kind='fixed0002_selected_integer_root_history_downstream_lineage_v1',
        entry=ref(Path(__file__)), original_integer_path_helper=ref(HELPER),
        source_byte_readback=ref(proof_path), original_source_SHA_rechecked=True,
        sides=result, allocated_handle_numbers_not_compared_across_runs=True,
        branch_or_state_weights_not_recomputed=True,
        original_four_node_factor_mass_enumeration_not_repeated=True,
        no_model_replay_or_GT_matching_or_new_numerical_oracle=True,
        exact64node_posterior_enumerated=False,
        same_prestate_single_event_intervention_proven=False,
        causal_quality_gain_or_full_F_or_A_K_accepted=False)
    with out.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(output=str(out),
        event4_keeps_event3_main_selected_class=result['main']['event4_projection_to_event3_component39']['exact_prior_selected_history_preserved'],
        event4_keeps_event3_off_selected_class=result['off']['event4_projection_to_event3_component39']['exact_prior_selected_history_preserved'],
        new_numeric_or_model_execution=False)))


if __name__ == '__main__':
    main()
