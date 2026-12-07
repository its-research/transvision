"""Candidate runtime enforcement of an externally admitted four-rank CPU map.

This validates/enforces a supplied reservation; it cannot establish ownership
of host CPUs or admit physical GPUs. No environment or affinity changes occur
on import or during validation.
"""
import math
import os


def validate_rank_cpu_map(groups, *, allowed_cpus, quota_cores, threads_per_rank=4):
    if type(threads_per_rank) is not int or threads_per_rank < 1:
        raise ValueError('positive explicit native thread count required')
    if not isinstance(groups, (list, tuple)) or len(groups) != 4:
        raise ValueError('four explicit rank CPU groups required')
    allowed = set(allowed_cpus)
    seen = set()
    normalized = []
    for group in groups:
        if not isinstance(group, (list, tuple)) or len(group) != threads_per_rank:
            raise ValueError('CPU group must match the selected per-rank thread count')
        if any(type(cpu) is not int or cpu < 0 for cpu in group):
            raise ValueError('invalid CPU index')
        mask = set(group)
        if len(mask) != len(group) or seen.intersection(mask):
            raise ValueError('overlapping CPU assignment')
        if not mask.issubset(allowed):
            raise ValueError('CPU outside effective affinity')
        seen.update(mask)
        normalized.append(tuple(sorted(mask)))
    if quota_cores is not None and (type(quota_cores) not in (int, float)
            or not math.isfinite(quota_cores) or quota_cores <= 0):
        raise ValueError('invalid observed CPU quota')
    return tuple(normalized)


def apply_rank_cpu_map(rank, groups, *, quota_cores, threads_per_rank=4):
    if type(rank) is not int or not 0 <= rank < 4:
        raise ValueError('rank outside four-GPU contract')
    masks = validate_rank_cpu_map(groups, allowed_cpus=os.sched_getaffinity(0),
                                  quota_cores=quota_cores, threads_per_rank=threads_per_rank)
    os.sched_setaffinity(0, masks[rank])
    if os.sched_getaffinity(0) != set(masks[rank]):
        raise RuntimeError('rank affinity readback differs')
    return {'rank':rank, 'CPU_affinity':list(masks[rank]),
            'native_threads':threads_per_rank, 'observed_quota_cores':quota_cores,
            'selected_threads_exceed_observed_quota':quota_cores is not None and quota_cores < sum(map(len,masks)),
            'quota_modified':False, 'host_resource_ownership_verified':False}
