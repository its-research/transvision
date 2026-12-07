"""Construct original logical loaders; does not claim RNG/runtime qualification.

All framework callbacks must be the SHA-admitted original implementations.
Caller must separately isolate main-process sampler NumPy RNG and Torch RNG
when creating/advancing iterators. This helper deliberately never iterates.
"""
from functools import partial


def build_logical_loader_pair(physical_rank, datasets, sampler_class,
                             data_loader_class, collate, worker_init_fn):
    if type(physical_rank) is not int or not 0 <= physical_rank < 4:
        raise ValueError("four physical ranks")
    logical_ranks = (physical_rank, physical_rank + 4)
    if type(datasets) is not dict or set(datasets) != set(logical_ranks):
        raise ValueError("one source-bound dataset per owned logical stream")
    # Dataset instances can hold mutable pipeline state. Do not silently share
    # one instance across two processes that were independent in the original.
    if datasets[logical_ranks[0]] is datasets[logical_ranks[1]]:
        raise ValueError("distinct dataset instances for original logical ranks")
    for callback in (sampler_class, data_loader_class, collate, worker_init_fn):
        if not callable(callback):
            raise ValueError("source-admitted framework callbacks required")
    loaders = {}
    for logical_rank in logical_ranks:
        dataset = datasets[logical_rank]
        sampler = sampler_class(dataset, 6, 8, logical_rank, seed=1337)
        loaders[logical_rank] = data_loader_class(
            dataset,
            batch_size=1,
            sampler=None,
            batch_sampler=sampler,
            num_workers=24,
            collate_fn=partial(collate, samples_per_gpu=6),
            pin_memory=False,
            worker_init_fn=partial(worker_init_fn, num_workers=24,
                                   rank=logical_rank, seed=1337),
        )
    return loaders
