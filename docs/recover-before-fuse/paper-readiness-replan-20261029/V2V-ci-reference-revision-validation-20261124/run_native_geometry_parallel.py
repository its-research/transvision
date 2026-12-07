"""Use a bounded set of independent sequence processes for an admitted geometry cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from assemble_native_sequence_replay import assemble, event_digest
from run_native_geometry import geometry_replay, native_ci, prepare_case
from transvision.models.event_track_v2x.detection_cache_v2 import canonical, sha_file
from transvision.models.event_track_v2x.forest_potentials import GeometryForestScorer
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol


def cpu_capacity(affinity, quota):
    if type(affinity) is not int or affinity <= 0:
        raise ValueError('positive Linux affinity required')
    maximum, period = quota.split()
    if int(period)<=0:
        raise ValueError('invalid cgroup CPU period')
    return affinity if maximum=='max' else min(affinity,int(maximum)//int(period))


def visible_cgroup_cpu_quotas():
    mount = Path('/sys/fs/cgroup')
    membership, = [line.split(':',2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
                   if line.startswith('0::')]
    root, = [Path(line.split()[3]) for line in Path('/proc/self/mountinfo').read_text().splitlines()
             if line.split()[4]==str(mount) and ' - cgroup2 ' in line]
    group = Path(membership)
    leaf = mount if group==Path('/') else mount/group.relative_to(root)
    if not leaf.is_dir() or not leaf.is_relative_to(mount):
        raise ValueError('unable to resolve the current Linux cgroup')
    quotas = [(parent/'cpu.max').read_text().strip() for parent in (leaf,*leaf.parents)
              if parent.is_relative_to(mount) and (parent/'cpu.max').is_file()]
    if not quotas:
        raise ValueError('no visible cgroup CPU quota')
    return quotas


def admit_workers(per_cohort, active_cohorts):
    if type(active_cohorts) is not int or not 2<=active_cohorts<=4:
        raise ValueError('two to four concurrent cohorts required')
    if type(per_cohort) is not int or not 2<=per_cohort<=9:
        raise ValueError('two to nine sequence workers per cohort required')
    affinity = len(os.sched_getaffinity(0))
    quotas = visible_cgroup_cpu_quotas()
    capacity = min(cpu_capacity(affinity,quota) for quota in quotas)
    if per_cohort*active_cohorts > capacity:
        raise ValueError('the combined cohort/sequence processes exceed the visible Linux CPU quota')
    return dict(affinity_cpus=affinity,cpu_max=quotas,capacity=capacity,
                active_cohorts=active_cohorts,per_cohort=per_cohort)


def initialize_sequence_worker():
    import torch

    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def run_sequence(cache_path,pin,sequence,events,folder,configuration,binding,fixture):
    name = binding.get('cohort')
    print('NATIVE_GEOMETRY_SHARD_STARTED',name,sequence,len(events),os.getpid(),flush=True)
    started = time.monotonic()
    with native_ci() as counts:
        try:
            receipt = geometry_replay(NativePaperCache(cache_path,pin),events,folder,
                protocol=PaperProtocol('v2v4real','official_test',evaluation_class='vehicle'),
                configuration=configuration,scorer=GeometryForestScorer(
                    process_noise=configuration['state']['process_noise']),
                model_binding=binding,fixture=fixture)
        except Exception as exc:
            failure_file = folder/'failure.json'
            detail = dict(cohort=name, sequence=sequence, pid=os.getpid(), error=str(exc))
            if failure_file.is_file():
                done = json.loads(failure_file.read_bytes())['completed_events']
                detail['completed_events'] = done
                if 0 <= done < len(events):
                    detail['next_scheduled_event'] = events[done]['event_id']
            print('NATIVE_GEOMETRY_SHARD_FAILED',json.dumps(detail),flush=True)
            raise
    assert receipt['completed_sequences']==[sequence] and receipt['completed_events']==len(events)
    elapsed = time.monotonic()-started
    print('NATIVE_GEOMETRY_SHARD_COMPLETE',name,sequence,len(events),os.getpid(),flush=True)
    return dict(events=len(events),schedule_sha256=event_digest(events),pid=os.getpid(),
                elapsed_seconds=elapsed,replay_receipt_sha256=sha_file(folder/'receipt.json'),
                replay_receipt=receipt,
                database_sha256=receipt['databases'][sequence]['sha256'],**counts)


def parallel_replay(cache,events,output,configuration,binding,workers,*,fixture=False):
    groups = {}
    for event in events:
        groups.setdefault(event['sequence_id'],[]).append(event)
    if type(workers) is not int or not 2<=workers<=len(groups):
        raise ValueError('bounded independent sequence workers required')
    output = Path(output).absolute()
    group_name = output.name
    with TemporaryDirectory(dir=output.parent,prefix=f'.{group_name}-sequences-') as scratch:
        shards={seq:Path(scratch)/f'seq-{index}' for index,seq in enumerate(groups)}
        receipts={}
        with ProcessPoolExecutor(workers,mp_context=get_context('spawn'),
                                 initializer=initialize_sequence_worker) as pool:
            futures={pool.submit(run_sequence,cache.root,cache.manifest_sha256,seq,group,shards[seq],
                                 configuration,binding,fixture):seq for seq,group in groups.items()}
            for future in as_completed(futures):
                seq=futures[future]
                receipts[seq]=future.result()
                done=sum(row['events'] for row in receipts.values())
                print('NATIVE_GEOMETRY_SEQUENCE_MERGE_STEP',binding.get('cohort'),done,len(events),flush=True)
        result=assemble(events,shards,output)
    assert set(result['completed_sequences'])==set(receipts)
    return result,receipts


def run_case(group,root,budget):
    cache,events,configuration,binding,seed,delay=prepare_case(group,root)
    source=Path(__file__)
    binding.update(sequence_parallel_runner_sha256=sha_file(source),
                   sequence_assembler_sha256=sha_file(source.with_name('assemble_native_sequence_replay.py')),
                   sequence_process_limit=budget['per_cohort'])
    output=root/f'output-{group}'
    started=time.monotonic()
    result,receipts=parallel_replay(cache,events,output,configuration,binding,budget['per_cohort'])
    assert result['completed_events']==1993 and len(result['completed_sequences'])==9
    replay_sha=sha_file(output/'receipt.json')
    details=output/'native-geometry-sequence-receipt.json'
    details.write_bytes(canonical(dict(cohort=group,events=len(events),budget=budget,sequences=receipts,
        elapsed_seconds=time.monotonic()-started,replay_receipt_sha256=replay_sha)))
    counts={key:sum(row[key] for row in receipts.values()) for key in ('calls','fallbacks')}
    (output/'native-geometry-ci-receipt.json').write_bytes(canonical(dict(
        cohort=group,seed=seed,delay_us=delay,reference_sha256=binding['reference_sha256'],
        geometry_replay_receipt_sha256=replay_sha,sequence_receipt_sha256=sha_file(details),**counts)))
    print('NATIVE_GEOMETRY_COMPLETE',group,result['completed_events'],counts,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',type=int,choices=range(9))
    parser.add_argument('root',type=Path)
    parser.add_argument('--sequence-processes',type=int,required=True)
    parser.add_argument('--active-cohorts',type=int,required=True)
    args = parser.parse_args()
    run_case(args.group,args.root,admit_workers(args.sequence_processes,args.active_cohorts))
