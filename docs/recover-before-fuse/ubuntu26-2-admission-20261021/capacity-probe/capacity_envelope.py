"""Synthetic allocation envelope using the frozen scorer types and trained model.

This is capacity evidence, never numerical qualification or formal replay.
Three maximum-size cases are deliberately retained simultaneously per rank.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time


def memory():
    result = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith(('MemAvailable:', 'MemTotal:')):
            result[line.split(':')[0]] = int(line.split()[1]) * 1024
    result['peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    result['CPU_seconds'] = time.process_time()
    return result


def work(rank, root, spec, barrier):
    root = Path(root)
    sys.path[:0] = [str(root), str(root / 'source')]
    import numpy as np
    import torch
    from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection, PaperForestTrackingConfig
    from transvision.models.event_track_v2x.identity_forest import IdentityNode
    from transvision.models.event_track_v2x.forest_row_context import ForestRowContext
    from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
    from transvision.models.event_track_v2x.forest_training import batched_row_logits
    from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.get_device_capability(rank) == (7, 5)
    assert 'sm_75' in torch.cuda.get_arch_list()
    prop = torch.cuda.get_device_properties(rank)
    assert 'GPU-' + str(prop.uuid).removeprefix('GPU-') == spec['selected_GPU_UUIDs'][rank]
    plan = json.loads((root / 'plan.json').read_text())
    config = PaperForestTrackingConfig(**json.loads(Path(plan['cases'][0]['configuration']['path']).read_text())['state'])
    assert config.parent_limit == 8
    cache = NativePaperCache(root / 'cache', plan['cache_manifest_sha256'])
    scorer, ck = load_identity_checkpoint(root / 'checkpoint', plan['checkpoint_sha256'], config=config, device=f'cuda:{rank}')
    assert ck['architecture'] == {'hidden': 128, 'heads': 4, 'dropout': 0.1}
    out = root / f'capacity-rank-{rank}'
    out.mkdir()
    rows = spec['maximum_rows_per_case']
    assert rows == 48000 and spec['retained_case_copies'] == 3
    started = time.monotonic()
    held = []
    marks = []
    for copy in range(3):
        observations = []
        contexts = []
        times = []
        decisions = []
        logits = []
        normalized = []
        for i in range(rows):
            # Constructors create independent float tuples, matching retained
            # production objects rather than sharing one prototype's buffers.
            node = IdentityNode(f'{i:064x}', i % 2, i + 1000000, i + 1000000, str(i))
            item = RawIdentityDetection('capacity-envelope', node, i, i + 1000000,
                (0., 0., 0., 4., 2., 1., 0., 0., 0.), np.eye(9), .5,
                np.zeros(203), f'{i:064x}')
            observations.append(item)
            indices = tuple(range(max(0, i - 8), i + 1))
            contexts.append(ForestRowContext(indices, tuple(observations[j] for j in indices), i + 1000000))
            times.append((i + 1000000, i))
            decisions.append(i + 1000000)
            logits.append(np.full(9, float(i), dtype=np.float64))
            normalized.append(np.full(9, float(i), dtype=np.float64))
        held.append((observations, contexts, times, decisions, logits, normalized))
        marks.append(dict(stage=f'retained-copy-{copy+1}', **memory()))
        print(json.dumps(dict(stage='capacity_retained_objects', rank=rank, copies=copy+1, rows=rows, **memory())), flush=True)
    # All four ranks retain all three cases before the CUDA and serialization
    # stages. No stage drops the preceding cases to manufacture a low peak.
    barrier.wait(timeout=900)
    observations, contexts, times, decisions, logits, normalized = held[-1]
    torch.cuda.reset_peak_memory_stats(rank)
    with torch.inference_mode():
        batch = contexts[-64:]
        assert all(len(c.indices) == 9 for c in batch)
        for _ in range(3):
            result = batched_row_logits(scorer.model, batch, max_nodes=9, max_batch=64,
                geometry_weight=ck['geometry_weight'], process_noise=config.process_noise)
            for c in batch:
                factors = scorer(c.observations, c.support, c.decision_us)
                assert len(factors.rows[-1]) == 9
            torch.cuda.synchronize(rank)
            assert all(torch.isfinite(r).all() for r in result)
    indices = np.full((rows, 9), -1, dtype=np.int64)
    lengths = np.zeros(rows, dtype=np.int64)
    for i, c in enumerate(contexts):
        lengths[i] = len(c.indices)
        indices[i, :len(c.indices)] = c.indices
    target = out / 'synthetic-case.npz'
    with target.open('xb') as stream:
        np.savez_compressed(stream,
            features=np.asarray([o.features for o in observations], dtype=np.float64),
            mean=np.asarray([o.mean for o in observations], dtype=np.float64),
            covariance=np.asarray([o.covariance for o in observations], dtype=np.float64),
            source=np.asarray([o.node.source_id for o in observations], dtype=np.int64),
            information_us=np.asarray([o.node.information_us for o in observations], dtype=np.int64),
            arrival_us=np.asarray([o.node.arrival_us for o in observations], dtype=np.int64),
            state_us=np.asarray([o.state_us for o in observations], dtype=np.int64),
            contexts=indices, lengths=lengths, decision_us=np.asarray(decisions, dtype=np.int64))
    # Retain the uncompressed audit arrays as well as all producer objects.
    with np.load(target, allow_pickle=False) as archive:
        audit_arrays = {name: archive[name] for name in archive.files}
    barrier.wait(timeout=900)
    marks.append(dict(stage='all-ranks-serialization-and-audit-arrays-live', **memory()))
    report = dict(rank=rank, GPU_UUID=spec['selected_GPU_UUIDs'][rank], rows_per_copy=rows,
        retained_copies=len(held), cache_frames=len(cache.index), measurements=marks,
        wall_seconds=time.monotonic()-started, **memory(),
        CUDA_allocated_peak=torch.cuda.max_memory_allocated(rank),
        CUDA_reserved_peak=torch.cuda.max_memory_reserved(rank),
        CUDA_mem_get_info=list(torch.cuda.mem_get_info(rank)),
        synthetic_archive_bytes=target.stat().st_size,
        audit_array_bytes=sum(a.nbytes for a in audit_arrays.values()),
        numeric_qualification=False, formal_scorer_started=False,
        complete_workload_resource_admitted=False,
        limitations=['Synthetic features and maximum parent counts; not actual numerical results',
                    'CUDA driver workspace and allocator behavior still require runtime headroom',
                    'This does not replace the complete original scorer or its independent audit'])
    (out / 'capacity.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(stage='capacity_rank_complete', **report)), flush=True)


if __name__ == '__main__':
    import torch.multiprocessing as mp
    root = Path(sys.argv[1])
    spec = json.loads((root / 'capacity-spec.json').read_text())
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(4)
    mp.spawn(work, args=(str(root), spec, barrier), nprocs=4, join=True)
