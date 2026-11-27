"""Use a verified RTX 3090 four-card group for the existing conditional-action checks."""
import fcntl
import json
from admit_3090_semantic_worker import POOLS
from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, save_once
from start_revised_structure_causal import replace_once

LABEL = 'conditional-action'
PLACEMENT = ROOT/'revised-conditional-action-3090-task.json'


def main():
    c = ClearML()
    admission = json.loads((ROOT/'revised-3090-admission-task.json').read_bytes())
    probe = c.get_task(admission['task'])
    assert digest(probe['script']['diff'].encode()) == admission['source_sha256']
    if probe['status'] != 'completed':
        print('admission task', probe['status'])
        return
    art = metadata_for(probe, 'semantic-worker-admission')
    raw = c.read_artifact(art)
    assert len(raw) == art['content_size'] and digest(raw) == art['hash']
    evidence = json.loads(raw)
    assert evidence['worker'] == probe['last_worker'] == '10.100.34.27-3090:gpu4,5,6,7'
    assert evidence['devices'] == ['NVIDIA GeForce RTX 3090']*4
    assert evidence['passes_current_worker_space_gate'] and evidence['cache_mount'][0] == '/clearml_agent_cache'
    reg = json.loads((ROOT/'revised-conditional-action-task.json').read_bytes())
    parent = c.get_task(reg['task'])
    assert probe['parent'] == parent['id'] and digest(parent['script']['diff'].encode()) == reg['source_sha256']
    if parent['status'] != 'created':
        print('original task', parent['status'])
        return
    line, = [l for l in parent['script']['diff'].splitlines() if l.startswith('    assert worker in ')]
    source = replace_once(parent['script']['diff'], line,
        '    assert worker == ' + repr(evidence['worker']) + ' and not sys.flags.optimize')
    pin = digest(source.encode())
    task = register_derived_task(c,parent,'V2V 3090 revised conditional action 34 43 '+pin[:14],
                                 'revised_conditional_action.py',source)
    record = dict(reg, task=task['id'], parent=parent['id'], source_sha256=pin,
                  admission=probe['id'], admission_sha256=art['hash'])
    save_once(PLACEMENT,encoded(record))
    if task['status']=='created':
        # A shared queue must route this single-host qualification to the admitted quartet.
        listeners = c._api('workers.get_all',{})['workers']
        if any(w['id']!=evidence['worker'] and not w.get('task') for w in listeners
               if any(q['name']=='GPU4-3090' for q in w.get('queues',[]))):
            print('another quartet could claim the shared queue')
            return
        print(task['id'],enqueue_on_idle_four(c,task['id'],pool_hosts=POOLS))
    else:
        print(task['id'],task['status'])


if __name__=='__main__':
    with (ROOT/'revised-conditional-action-task.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
