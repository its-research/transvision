"""Run the archive-bound frozen structure and causal oracles on both revised units."""
import argparse
import ast
import fcntl
import json

from prepare_control_census import (
    ClearML, ROOT, digest, encoded, enqueue_on_idle_four, metadata_for,
    register_derived_task, save_once,
)
from start_revised_raw_factors import POOLS

PARENT = 'b7d728d006454cab88685837a34bbd5f'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected parent source for {old[:80]}')
    return source.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--conditional-action', action='store_true')
    modes.add_argument('--fresh-state', action='store_true')
    args = parser.parse_args()
    kinds = "('conditional_action_search',)" if args.conditional_action else "('causal','structure')"
    label = 'conditional-action' if args.conditional_action else 'structure-causal'
    if args.fresh_state:
        kinds, label = "('fresh_state',)", 'fresh-state'
    entry = 'revised_' + label.replace('-', '_') + '.py'
    client = ClearML()
    registration = json.loads((ROOT / 'revised-raw-factors-task.json').read_bytes())
    reference = digest((ROOT / 'project-acceptance-reference.json').read_bytes())
    prior = client.get_task(registration['task'])
    assert prior['status'] == 'completed' and registration['reference_sha256'] == reference
    assert digest(prior['script']['diff'].encode()) == registration['source_sha256']
    for spec in registration['specs']:
        unit = spec['unit']
        for kind in ('archive-readback', 'raw', 'factors'):
            art = metadata_for(prior, f'unit{unit}-independent-{kind}')
            raw = client.read_artifact(art)
            assert digest(raw) == art['hash'] and len(raw) == art['content_size']
            report = json.loads(raw)
            if kind == 'archive-readback':
                assert report['reference_sha256'] == reference and report['pair_sha256'] == spec['pair_sha256']
                assert report['archive'] == spec['archive'] and report['all_event_ids_and_serialized_outputs_verified']
                db_hash = report['database']['sha256']
                spec['readback_pin'] = dict(bytes=len(raw), sha256=digest(raw))
            else:
                assert report['database_sha256'] == db_hash
                flag = ('all_203_features_and_world_state_values_bound_to_raw_cache' if kind == 'raw'
                        else 'independent_logits_and_factors_recomputed')
                assert report[flag] is True
    parent = client.get_task(PARENT)
    source = parent['script']['diff']
    node, = [n for n in ast.parse(source).body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], 'id', '') == 'SPECS']
    lines = source.splitlines(True)
    lines[node.lineno-1:node.end_lineno] = ['SPECS=' + repr(registration['specs']) + '\n']
    source = ''.join(lines)
    workers = tuple(host + ':' + cards for host in POOLS.values()
                    for cards in ('gpu0,1,2,3', 'gpu4,5,6,7'))
    for old, new in [
        ('67175ab3dbe149a59d77606a8b710e8e', prior['id']),
        ("'%n,q);r=json", "'%n,q,spec['readback_pin']);r=json"),
        ("'unit%d-complete-resume'%n,a,spec['archive']", "spec['archive_ref']['key'],a,spec['archive']"),
        ("('causal','conditional_action_search')", kinds),
        ("('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7')", repr(workers)),
    ]:
        source = replace_once(source, old, new)
    if args.fresh_state:
        from build_revised_fresh import sources
        files = sources()
        source = replace_once(source, '    for spec in SPECS:', '    for name,text in ' + repr(files)
            + ".items(): (root/name).write_text(text)\n    for spec in SPECS:")
        source = replace_once(source, "                    if k=='causal' and needs_expand:",
            "                    args=[str(root/'revised_fresh_driver.py'),'--database',str(db),'--database-sha256',p['sha256'],'--output',str(out),'--archive',str(a),'--sequence',spec['spec']['sequence_id'],'--manifest',pinhash,'--reference',r['reference_sha256'],'--witnesses',str({34:209,43:32}[n])]\n                    if k=='causal' and needs_expand:")
    compile(source, entry, 'exec')
    sha = digest(source.encode())
    task = register_derived_task(client, parent, 'V2V revised CI 34 43 ' + label.replace('-', ' ') + ' ' + sha[:14],
                                 entry, source)
    save_once(ROOT / f'revised-{label}-task.json', encoded(dict(
        task=task['id'], parent=PARENT, readback_task=prior['id'], source_sha256=sha,
        reference_sha256=reference)))
    print(task['id'], task['status'])
    if task['status'] == 'created':
        if args.conditional_action:
            with (ROOT/'revised-conditional-action-task.json').open('rb') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if (ROOT/'revised-conditional-action-3090-task.json').exists():
                    print('3090 placement already registered')
                    return
                print(enqueue_on_idle_four(client, task['id'], pool_hosts=POOLS))
        else:
            print(enqueue_on_idle_four(client, task['id'], pool_hosts=POOLS))


if __name__ == '__main__':
    main()
