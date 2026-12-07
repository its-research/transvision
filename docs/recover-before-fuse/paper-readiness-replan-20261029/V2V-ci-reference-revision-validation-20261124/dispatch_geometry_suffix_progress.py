"""Deploy the instrumented replacement from the exact stopped final32 runner."""
import hashlib
from pathlib import Path

from prepare_control_census import ClearML, register_derived_task

OLD = '0c075c84b90d4300a322d4bf259c574e'


def program(s):
    def replace(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(old)
        s = s.replace(old, new)

    helper = Path(__file__).with_name('geometry_suffix_progress.py').read_text()
    replace('def run_suffix(root, group, archive):', helper + '''
def run_suffix(root, group, archive):
    progress = ReplayProgress(group)
    try:
        progress.step('initialize')
        return replay(root, group, archive, progress)
    finally:
        progress.close()

def replay(root, group, archive, progress):''')
    a = s.index('    with tarfile.open(archive) as tar:', s.index('def replay('))
    b = s.index('    with sqlite3.connect', a)
    s = s[:a] + """    progress.step('extract_checkpoint')
    receipt = extract_checkpoint(archive, path)
    assert receipt['group'] == group
""" + s[b:]
    for token, phase in [('cache, events, config, binding', 'prepare_inputs'),
                         ('tracker = SharedRetiredPrefixTracker.open', 'open_tracker'),
                         ("with tarfile.open(output,'w:gz'", 'archive')]:
        replace('    ' + token, f"    progress.step('{phase}')\n    " + token)
    replace('                before=time.monotonic()', """                progress.step('replay', event['event_id'])
                before=time.monotonic()""")
    replace('        store.write_text(source.replace(old,new))', '''        source = source.replace(old,new)
        # Owner validation only admits live components. Their members are materialized.
        guard = "        count = self.db.execute('SELECT count(*) FROM observations').fetchone()[0]"
        start = source.index('    def validate(self):')
        pos = source.index(guard, start)
        source = source[:pos] + """        if self.db.execute('SELECT 1 FROM retired_member_spans s JOIN component_catalog c USING(component) WHERE c.live=1 LIMIT 1').fetchone():
            raise ValueError('live component has retired member spans')
""" + source[pos:]
        join = 'LEFT JOIN component_members m ON m.component=o.component AND m.global_i=o.global_i'
        assert source.count(join) == 1
        store.write_text(source.replace(join, join.replace('component_members', 'materialized_members')))''')
    compile(s, 'geometry_suffix_worker.py', 'exec')
    return s


if __name__ == '__main__':
    client = ClearML()
    old = client.get_task(OLD)
    assert old['status'] == 'stopped'
    source = program(old['script']['diff'])
    name = 'V2V geometry seed1337 monitored final32 ' + hashlib.sha256(source.encode()).hexdigest()[:12]
    job = register_derived_task(client, old, name, 'geometry_suffix_worker.py', source)
    if job['status'] == 'created':
        queue, = client._api('queues.get_all', {'name': '^GPU4-5090$'})['queues']
        client._api('tasks.enqueue', dict(task=job['id'], queue=queue['id']))
    print(job['id'])
