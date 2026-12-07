"""Reuse the pinned native evaluator's repeated per-track score means across draws."""
from itertools import repeat

import numpy as np

from tools.event_track_v2x.evaluate_v2v4real_native_vehicle import original_native_sum


class NativeScoreHistory:
    """Store track membership for each evaluator pass without changing score arithmetic."""

    def __init__(self, tracks, passes):
        if type(passes) is not int or passes < 1:
            raise ValueError('positive evaluator pass count required')
        ids = np.array(list(tracks), dtype=np.int64)
        partitions = {}
        for index, samples in enumerate(tracks.values()):
            if not samples:
                raise ValueError('a track must have at least one score')
            total = original_native_sum(samples)
            partitions.setdefault(len(samples), []).append((index, total / float(len(samples))))
        scores = np.empty((passes, len(ids)), dtype=np.float64)
        for length, group in partitions.items():
            indices = np.fromiter((i for i,_ in group),dtype=np.intp,count=len(group))
            averages = np.fromiter((value for _,value in group),dtype=np.float64,count=len(group))
            for step in range(passes):
                scores[step,indices] = averages
                if step + 1 < passes and length > 1:
                    # Add one value per detection, exactly as the author evaluator does.
                    # Multiplication by the track length can change equality at a cutoff.
                    accumulated = np.zeros_like(averages)
                    for _ in repeat(None,length):
                        np.add(accumulated,averages,out=accumulated)
                    averages = accumulated/float(length)
        if not np.isfinite(scores).all():
            raise ValueError('finite native track scores required')
        order = scores.argsort(axis=1)
        self.scores = scores
        self.sorted_scores = np.take_along_axis(scores,order,axis=1)
        self.sorted_ids = ids[order]

    def active(self, pass_index, cutoff):
        if type(pass_index) is not int or not 0 <= pass_index < len(self.scores) or np.isnan(cutoff):
            raise ValueError('invalid native evaluator pass or cutoff')
        lower = np.searchsorted(self.sorted_scores[pass_index],cutoff,side='left')
        return frozenset(self.sorted_ids[pass_index,lower:].tolist())
