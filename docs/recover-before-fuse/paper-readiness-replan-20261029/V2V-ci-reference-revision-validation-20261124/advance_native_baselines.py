"""Advance native baseline replay, independent conversion and formal evaluation."""
import argparse
import json

from collect_native_clearml import CoverageReader,OUT
from collect_native_m1_metrics import main as collect_metrics
from collect_pair_trackeval import collect as collect_trackeval, combine as combine_trackeval
from collect_pair_trackeval import paired_summary, pooled_summary
from dispatch_native_geometry import main as dispatch_geometry
from dispatch_native_identity_baselines import METHODS as IDENTITY_METHODS, main as dispatch_identity
from dispatch_native_learned_ci import ROOT,idle_queue,main as dispatch_pair
from dispatch_native_m1_metrics import main as dispatch_metrics
from dispatch_native_m1_readback import main as dispatch_readback
from dispatch_native_restricted_priority import OUTPUT as PRIORITY_OUTPUT, dispatch as dispatch_priority
from dispatch_native_restricted_teacher import enqueue_registered as enqueue_teacher
from dispatch_native_restricted_teacher_readback import dispatch_ready as advance_teacher_readbacks
from dispatch_pair_trackeval import main as dispatch_trackeval
from join_native_m1_metrics import combine as combine_native_methods, join
from join_native_delay_effects import join_if_ready as join_delay_effects
from join_native_pair_ablations import join_if_ready as join_pair_ablations
from join_native_rbf_ablation import join_if_ready as join_rbf_ablation, join_restricted_priority_if_ready
from probe_native_bootstrap_resources import watch as watch_bootstrap_resources
from qualify_native_geometry_parallel import advance_registered as advance_geometry_qualification
from read_native_metric_receipt import digest
from stage_native_bootstrap_resampled_qualification import manage as advance_resampled_qualification
from stage_native_bootstrap_reuse_qualification import advance as advance_bootstrap_qualification
from stage_native_iou_qualification import advance_qualification
from sync_native_m4_paper_row import main as sync_native_paper, sync_auxiliary as sync_native_paper_aux

METHODS = ('M2','geometry','M3','M4','M0',*IDENTITY_METHODS)


def registered(path):
    return json.loads(path.read_bytes()) if path.exists() else []


def ready_archives(client,row,keys):
    task = client._api('tasks.get_by_id',{'task':row['task']})['task']
    if task['status']!='completed':
        return False
    assets = {a['key'] for a in task.get('execution',{}).get('artifacts',[])}
    return set(keys)<=assets


def ready_geometry_readback(client, replays, conversions):
    """Collect published cohorts early while reserving a partner for the last one."""
    remaining = set(range(9)).difference(g for row in conversions for g in row['groups'])
    available = set()
    for row in replays:
        needed = remaining.intersection(row['groups'])
        if not needed:
            continue
        task = client.get_task(row['task'])
        if task['status'] not in ('in_progress','completed'):
            continue
        keys = {asset['key'] for asset in task.get('execution',{}).get('artifacts',[])}
        available.update(g for g in needed if f'geometry-{g}' in keys)
    batch = sorted(available)[:5]
    if len(remaining) - len(batch) == 1:
        batch = batch[:-1]
    return batch if len(batch) >= 2 else []


def metric_marker(prefix,groups):
    name = '-'.join(map(str,groups))
    return OUT/prefix/f'{prefix}-metric-dispatch-{name}.json'


def collect(method):
    prefix = method.lower()
    root = OUT/prefix
    if not any(root.glob(f'{prefix}-metric-dispatch-*.json')):
        return False
    collect_metrics(method)
    if len(list(root.glob('cohort*/independent-metrics.json')))!=9:
        return False
    evidence = ROOT/f'{prefix}-official-comparison.json'
    if not evidence.exists():
        join(prefix)
    return evidence.exists()


def collect_auxiliary(method):
    prefix = method.lower()
    summary = ROOT/f'{prefix}-trackeval-pooled-bootstrap.json'
    if summary.exists():
        return True
    groups = list(range(9))
    jobs = registered(ROOT/f'{prefix}-trackeval-dispatch.json')
    if not jobs:
        return False
    client = CoverageReader()
    tasks = [client._api('tasks.get_by_id', {'task':row['task']})['task'] for row in jobs]
    if not any(asset['key'].startswith('trackeval-') for task in tasks
               for asset in task.get('execution',{}).get('artifacts',[])):
        return False
    accepted = collect_trackeval(method)
    if set(accepted) != set(groups) or any(task['status'] != 'completed' for task in tasks):
        return False
    paired_summary(method, accepted)
    pooled_summary(method, accepted, collect_trackeval('main'))
    combine_trackeval()
    return summary.exists()


def advance(methods):
    join_delay_effects()
    join_rbf_ablation()
    join_restricted_priority_if_ready()
    join_pair_ablations()
    formal_sources = {method.lower():ROOT/f'{method.lower()}-official-comparison.json'
                      for method in ('M4','M0') if method in methods}
    formal_sources = {method:path for method,path in formal_sources.items() if path.exists()}
    if formal_sources:
        try:
            table = ROOT/'native-methods-comparison.json'
            combined = json.loads(table.read_bytes()) if table.exists() else {}
            pins = combined.get('source_comparison_sha256',{})
            if any(pins.get(method) != digest(path) for method,path in formal_sources.items()):
                combine_native_methods()
            sync_native_paper(write=True,quiet=True)
        except (AssertionError, ValueError, KeyError, OSError) as error:
            print('Native paper synchronization pending',str(error) or type(error).__name__,flush=True)
    auxiliary_sources = {method.lower():ROOT/f'{method.lower()}-trackeval-pooled-bootstrap.json'
                         for method in ('M4','M0') if method in methods}
    auxiliary_sources = {method:path for method,path in auxiliary_sources.items() if path.exists()}
    if auxiliary_sources:
        try:
            table = ROOT/'native-methods-trackeval-comparison.json'
            combined = json.loads(table.read_bytes()) if table.exists() else {}
            pins = combined.get('pooled_bootstrap_sha256',{})
            if any(pins.get(method) != digest(path) for method,path in auxiliary_sources.items()):
                combine_trackeval()
            sync_native_paper_aux(write=True,quiet=True)
        except (AssertionError, ValueError, KeyError, OSError) as error:
            print('Native auxiliary paper synchronization pending',str(error) or type(error).__name__,flush=True)
    client = CoverageReader()
    if 'M4' in methods:
        advance_qualification(client)
        advance_bootstrap_qualification(client)
        try:
            advance_resampled_qualification(client)
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            print('Resampled qualification readback failed',
                  str(error) or type(error).__name__, flush=True)
        try:
            probe = watch_bootstrap_resources(client)
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            print('Native bootstrap resource probe pending',str(error) or type(error).__name__,flush=True)
        else:
            if probe:
                return 'native_bootstrap','resource_probe',probe['task']
    if 'geometry' in methods:
        try:
            advance_geometry_qualification(client)
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            print('Geometry qualification readback pending',str(error) or type(error).__name__,flush=True)
    if IDENTITY_METHODS[0] in methods:
        try:
            teacher_readbacks = advance_teacher_readbacks(client,enqueue=True)
        except (AssertionError, KeyError, OSError, TypeError, ValueError) as error:
            print('Restricted teacher independent readback pending',str(error) or type(error).__name__,flush=True)
        else:
            for batch in teacher_readbacks:
                if batch['submitted']:
                    return 'restricted_teacher','independent_readback',batch['groups']
    queue = idle_queue(client)
    if not queue:
        return None
    for method in methods:
        prefix = method.lower()
        for row in registered(ROOT/f'{prefix}-conversion-dispatch.json'):
            groups = row['groups']
            marker = metric_marker(prefix,groups)
            if marker.exists() or not ready_archives(client,row,(f'{prefix}-converted-{g}' for g in groups)):
                continue
            try:
                dispatch_metrics(groups,queue['name'],method=method)
            except (AssertionError, KeyError, ValueError) as error:
                print('Formal metric dispatch validation failed', method, groups,
                      str(error) or type(error).__name__, flush=True)
                continue
            if marker.exists():
                return method,'formal_metrics',groups
    for method in methods:
        prefix = method.lower()
        replay = registered(ROOT/f'{prefix}-nine-dispatch.json')
        index = ROOT/f'{prefix}-conversion-dispatch.json'
        conversions = registered(index)
        if method == 'geometry':
            groups = ready_geometry_readback(client,replay,conversions)
            if groups and dispatch_readback(groups,method=method):
                return method,'independent_conversion',groups
            continue
        requested = {tuple(r['groups']) for r in conversions}
        for row in replay:
            groups = row['groups']
            if tuple(groups) in requested or not ready_archives(client,row,(f'{prefix}-{g}' for g in groups)):
                continue
            dispatch_readback(groups,method=method)
            if any(r['groups']==groups for r in registered(index)):
                return method,'independent_conversion',groups
    for method in methods:
        prefix = method.lower()
        if not (ROOT/f'{prefix}-official-comparison.json').exists():
            continue
        if registered(ROOT/f'{prefix}-trackeval-dispatch.json'):
            continue
        groups = list(range(9))
        if dispatch_trackeval(method, groups):
            return method, 'auxiliary_metrics', groups
    if 'geometry' in methods:
        try:
            groups = advance_geometry_qualification(client,queue)
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            print('Geometry qualification dispatch or readback pending',
                  str(error) or type(error).__name__,flush=True)
        else:
            if groups:
                return 'geometry','parallel_qualification',groups
    if 'M4' in methods and (qualification := advance_qualification(client,queue)):
        return 'M4','iou_reuse_qualification',qualification['groups']
    if 'M4' in methods and (qualification := advance_bootstrap_qualification(client,queue)):
        return 'M4','bootstrap_reuse_qualification',qualification['groups']
    for method in methods:
        if method == IDENTITY_METHODS[0] and 'M4' in methods:
            try:
                qualification = advance_resampled_qualification(client,queue)
            except (AssertionError, KeyError, TypeError, ValueError) as error:
                print('Resampled qualification pending', str(error) or type(error).__name__, flush=True)
            else:
                if qualification:
                    return 'M4','resampled_reuse_qualification',[int(g) for g in qualification['draw_specs']]
            try:
                if len(list(PRIORITY_OUTPUT.glob('cohort*-priority-upload.json'))) >= 2:
                    if (fit := dispatch_priority(True, client=client, queue=queue, quiet=True)):
                        return 'restricted_priority','fit',fit['groups']
                if (teacher := enqueue_teacher(client,queue)):
                    return 'restricted_teacher','replay',teacher['groups']
            except (AssertionError, KeyError, TypeError, ValueError) as error:
                print('Restricted support dispatch validation failed',
                      str(error) or type(error).__name__, flush=True)
        prefix = method.lower()
        index = ROOT/f'{prefix}-nine-dispatch.json'
        replay = registered(index)
        if len(replay)>=2:
            continue
        if any(client._api('tasks.get_by_id',{'task':r['task']})['task']['status'] in ('failed','stopped')
               for r in replay):
            continue
        if method=='geometry':
            row = dispatch_geometry()
        elif method in IDENTITY_METHODS:
            row = dispatch_identity(method)
        else:
            row = dispatch_pair(method=method)
        if row:
            return method,'replay',row['groups']
    return None


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods',nargs='*',choices=METHODS)
    args = parser.parse_args()
    methods = args.methods or METHODS
    progress = advance(methods)
    if progress:
        print(progress,flush=True)
    for method in methods:
        collect(method)
        collect_auxiliary(method)
