"""Preparation only: retain original rank partitions on three L40 GPUs.

This module does not dispatch or execute scientific work. The producer must
accept separate logical-rank and physical-device arguments before integration.
Linux numerical, resource and payload authorization gates remain required.
"""


def rank_waves(world_size, physical_gpu_count=3):
    if world_size not in (4, 8) or physical_gpu_count != 3:
        raise ValueError("Only original 4/8 logical ranks on 3 L40 GPUs")
    return [
        [(rank, rank - start) for rank in range(start, min(start + 3, world_size))]
        for start in range(0, world_size, 3)
    ]


def sequence_assignments(sequence_ids, world_size):
    if len(sequence_ids) != len(set(sequence_ids)):
        raise ValueError("Duplicate sequence IDs")
    ordered = sorted(sequence_ids)
    return {rank: ordered[rank::world_size] for rank in range(world_size)}


def validate_layout(sequence_ids, world_size):
    assignments = sequence_assignments(sequence_ids, world_size)
    waves = rank_waves(world_size)
    scheduled = [rank for wave in waves for rank, device in wave]
    if scheduled != list(range(world_size)):
        raise ValueError("Logical rank coverage changed")
    for wave in waves:
        devices = [device for rank, device in wave]
        if len(set(devices)) != len(devices) or any(d not in range(3) for d in devices):
            raise ValueError("Physical GPU collision")
    return {"waves": waves, "original_sequence_assignments": assignments}
