"""Dispatch three bounded checkpoint diagnostics on an idle four-GPU worker."""
import ast
import hashlib
from pathlib import Path
from collect_revised_coverage import CoverageReader
from prepare_control_census import register_derived_task

PARENT = '81f6e1e2eece4c86b71484c33c94da2b'

if __name__ == '__main__':
    c = CoverageReader()
    parent = c.get_task(PARENT)
    source = parent['script']['diff']
    tree = ast.parse(source)
    function, = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='replay']
    lines = source.splitlines(keepends=True)
    replacement = """def replay(root, group, archive, progress):
    from profile_geometry_checkpoint_sql import profile
    return profile(root, group, archive, progress)
"""
    source = ''.join(lines[:function.lineno-1])+replacement+''.join(lines[function.end_lineno:])
    # Import the helper from the actual entry module without re-running Task.init.
    helper = Path(__file__).with_name('profile_geometry_checkpoint_sql.py').read_text()
    helper = helper.replace('from geometry_event_parallel_probe import extract_checkpoint',
                            'from geometry_sql_profile_worker import extract_checkpoint')
    anchor = "        sys.path.insert(0,str(root))"
    assert source.count(anchor)==1
    source = source.replace(anchor, "        (root/'profile_geometry_checkpoint_sql.py').write_text("+repr(helper)+")\n"+anchor)
    source = source.replace("f'parallel-event278-{group}'", "f'sql-profile-{group}'")
    compile(source,'geometry_sql_profile_worker.py','exec')
    workers=c._api('workers.get_all',{})['workers']
    host=[w for w in workers if w['id'].startswith('10.100.34.27-3090:')]
    if not host or any(w.get('task') for w in host):
        raise ValueError('3090 host is occupied')
    q,=c._api('queues.get_all',{'name':'^GPU4-3090$'})['queues']
    if q.get('entries'):raise ValueError('queue occupied')
    job=register_derived_task(c,parent,'V2V geometry three-cohort bounded SQL probe '+hashlib.sha256(source.encode()).hexdigest()[:12],
                              'geometry_sql_profile_worker.py',source)
    if job['status']=='created':
        c._api('tasks.enqueue',dict(task=job['id'],queue=q['id']))
    print(job['id'])
