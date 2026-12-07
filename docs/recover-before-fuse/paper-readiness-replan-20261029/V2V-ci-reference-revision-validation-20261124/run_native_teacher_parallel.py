"""Replay independent teacher sequences in separate CPU processes and assemble their outputs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from assemble_native_sequence_replay import assemble
from transvision.models.event_track_v2x import recovery_off_paper_runtime
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
from transvision.models.event_track_v2x.paper_v2v_ci_reference import positive_size_ci


def initialize(cache_root, cache_pin, configuration, protocol, binding, scorer, reference, fixture):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    global CONTEXT
    CONTEXT = (NativePaperCache(cache_root,cache_pin),configuration,protocol,binding,scorer,reference,fixture)


def run_sequence(sequence, events, output):
    cache,configuration,protocol,binding,scorer,reference,fixture = CONTEXT
    pid = os.getpid()
    print('RESTRICTED_TEACHER_SEQUENCE_STARTED',sequence,len(events),'pid',pid,flush=True)
    context = positive_size_ci(*reference) if reference is not None else nullcontext()
    with context as ci:
        receipt = recovery_off_paper_runtime.replay(cache,events,output,configuration=configuration,
                   protocol=protocol,model_binding=binding,scorer=scorer,fixture=fixture)
    if receipt['completed_sequences'] != [sequence] or receipt['completed_events'] != len(events):
        raise ValueError('teacher sequence produced an incomplete receipt')
    print('RESTRICTED_TEACHER_SEQUENCE_COMPLETE',sequence,len(events),'pid',pid,flush=True)
    return {'events':len(events),'pid':pid,'ci':ci or {'calls':0,'fallbacks':0}}


def parallel_replay(cache, events, output, *, workers, configuration, protocol, model_binding, scorer,
                    reference=None, fixture=False):
    if configuration.get('allocation') != 'teacher':
        raise ValueError('restricted teacher sequence runner requires teacher allocation')
    events = tuple(events)
    groups = {}
    for event in events:
        groups.setdefault(event['sequence_id'],[]).append(event)
    if type(workers) is not int or not 2 <= workers <= len(groups):
        raise ValueError('two or more independent teacher sequences are required')
    if not fixture and (reference is None or reference[1] != model_binding['v2v_ci_reference_sha256']):
        raise ValueError('teacher sequence runner requires the bound CI reference')
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    completed = {}
    count = 0
    with TemporaryDirectory(dir=output.parent,prefix='.teacher-sequences-') as temporary:
        shards = {seq:Path(temporary)/f'seq-{i}' for i,seq in enumerate(groups)}
        arguments = (cache.root,cache.manifest_sha256,configuration,protocol,model_binding,scorer,reference,fixture)
        with ProcessPoolExecutor(workers,mp_context=get_context('spawn'),initializer=initialize,
                                 initargs=arguments) as pool:
            futures = {pool.submit(run_sequence,seq,group,shards[seq]):seq for seq,group in groups.items()}
            for future in as_completed(futures):
                completed[futures[future]] = result = future.result()
                count += result['events']
                print('RESTRICTED_TEACHER_SEQUENCE_MERGE_STEP',count,len(events),flush=True)
        receipt = assemble(events,shards,output)
    return receipt, completed
