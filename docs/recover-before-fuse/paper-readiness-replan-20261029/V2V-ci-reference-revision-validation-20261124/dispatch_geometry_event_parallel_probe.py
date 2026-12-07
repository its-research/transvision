"""Validate three real event replays with per-cohort scoring process pools."""
import hashlib
from pathlib import Path

from collect_revised_coverage import CoverageReader
from prepare_control_census import register_derived_task

PARENT = '243d9ea3815040498b75df977450be8b'


def source(parent):
    script = parent['script']['diff']
    def replace(old, new):
        nonlocal script
        if script.count(old) != 1:
            raise ValueError(f'ambiguous runner anchor: {old}')
        script = script.replace(old, new)
    quota = Path(__file__).with_name('geometry_cpu_quota.py').read_text()
    replace("\n    quotas = visible_cgroup_cpu_quotas()", "\n    from geometry_cpu_quota import visible_cpu_quotas\n    quotas = visible_cpu_quotas()")
    replace("                    failures.append((group,repr(exc)))", "                    import traceback\n                    traceback.print_exc()\n                    failures.append((group,repr(exc)))")
    helper = Path(__file__).with_name('parallel_geometry_event.py').read_text()
    replace("        sys.path.insert(0,str(root))",
            "        (root/'parallel_geometry_event.py').write_text(" + repr(helper) + ")\n        (root/'geometry_cpu_quota.py').write_text(" + repr(quota) + ")\n        sys.path.insert(0,str(root))")
    replace("                  capacity=capacity, active_cohorts=3, per_cohort=1)",
            "                  capacity=capacity, active_cohorts=3, per_cohort=8)")
    replace("    if capacity < 3:", "    if capacity < 27:")
    replace("    sequence = tracker.sequence_id", """    from parallel_geometry_event import ParallelGeometryScorer, install_local_component_views, install_live_indexed_queries
    progress.step('install_component_views')
    install_local_component_views(tracker, progress)
    install_live_indexed_queries(tracker)
    scorer = ParallelGeometryScorer(GeometryForestScorer(process_noise=config['state']['process_noise']), 8, group)
    sequence = tracker.sequence_id""")
    replace("stream = PersistentForestCacheStream(cache,tracker,GeometryForestScorer(process_noise=config['state']['process_noise']),origin_us=origin)",
            "stream = PersistentForestCacheStream(cache,tracker,scorer,origin_us=origin)")
    replace("            for ordinal,event", "            from parallel_geometry_event import install_parallel_contexts\n            install_parallel_contexts(stream, scorer)\n            for ordinal,event")
    replace("enumerate(selected[start:],start)", "enumerate(selected[start:start+1],start)")
    replace("            committed=tracker.meta['events']", "            scorer.close()\n            committed=tracker.meta['events']")
    replace("f'member-spans-complete-{group}'", "f'parallel-event278-{group}'")
    replace("    import resource, os, sys, socket", "    import resource, os, sys, socket\n    assert committed == 279 and error is None, error")
    # The external helper owns the heartbeat frame, so retain its actual caller.
    replace("        while frame and frame.f_code.co_filename == __file__:",
            "        while frame and frame.f_code.co_name in ('emit', 'step'):")
    compile(script, 'geometry_event_parallel_probe.py', 'exec')
    return script


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', choices=('GPU4-5090','GPU4-3090'), default='GPU4-5090')
    args = parser.parse_args()
    client = CoverageReader()
    parent = client.get_task(PARENT)
    program = source(parent)
    task = register_derived_task(client, parent, 'V2V geometry per-event eight-process probe ' +
                                hashlib.sha256(program.encode()).hexdigest()[:12],
                                'geometry_event_parallel_probe.py', program)
    if task['status'] == 'created':
        workers = client._api('workers.get_all', {})['workers']
        prefix = '10.100.34.130-5090:' if args.queue == 'GPU4-5090' else '10.100.34.27-3090:'
        host = [w for w in workers if w['id'].startswith(prefix)]
        candidates = [w for w in host if len(w['id'].split('gpu')[1].split(',')) == 4 and not w.get('task')]
        if not candidates or any(w.get('task') for w in host if len(w['id'].split('gpu')[1].split(',')) == 8):
            raise ValueError('no nonoverlapping idle four-GPU worker')
        queue, = client._api('queues.get_all', {'name': '^'+args.queue+'$'})['queues']
        if queue.get('entries'):
            raise ValueError('5090 queue occupied')
        client._api('tasks.enqueue', dict(task=task['id'], queue=queue['id']))
    print(task['id'])
