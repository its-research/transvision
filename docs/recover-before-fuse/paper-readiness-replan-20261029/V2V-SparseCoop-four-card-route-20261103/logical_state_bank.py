"""Opaque two-logical-stream state/RNG scheduler; no framework dependency.

Callbacks must capture all non-parameter state and preserve autograd semantics.
This scheduler does not discover complete SparseCoop state or prove backward.
"""
from copy import deepcopy


class LogicalStateBank:
    def __init__(self, physical_rank, capture_state, restore_state, capture_rng, restore_rng, initial_rngs):
        if type(physical_rank) is not int or not 0 <= physical_rank < 4:
            raise ValueError('four physical ranks')
        self.streams = (physical_rank, physical_rank + 4)
        if set(initial_rngs) != set(self.streams):
            raise ValueError('two source-bound initial logical RNG states')
        self.capture_state, self.restore_state = capture_state, restore_state
        self.capture_rng, self.restore_rng = capture_rng, restore_rng
        prototype = capture_state()
        self._states = {rank: deepcopy(prototype) for rank in self.streams}
        self._rngs = deepcopy(initial_rngs)
        self._active = None
        self._step = None
        self._previous_step = -1
        self._next = 0
        self._poisoned = False

    def begin(self, optimizer_step, logical_rank):
        if self._poisoned or self._active is not None:
            raise ValueError('no failed or unfinished stream')
        if type(optimizer_step) is not int or optimizer_step != self._previous_step + 1:
            raise ValueError('next original optimizer step')
        if self._next >= 2:
            raise ValueError('optimizer update still required')
        if logical_rank != self.streams[self._next] or type(logical_rank) is not int:
            raise ValueError('same ordered logical stream identities')
        if self._step is not None and self._step != optimizer_step:
            raise ValueError('two streams in the same logical batch')
        try:
            self.restore_state(deepcopy(self._states[logical_rank]))
            self.restore_rng(deepcopy(self._rngs[logical_rank]))
        except BaseException:
            self._poisoned = True
            raise
        self._step = optimizer_step
        self._active = logical_rank

    def finish(self, backward_complete):
        if self._poisoned or self._active is None or backward_complete is not True:
            raise ValueError('caller must complete this stream backward before switching')
        rank = self._active
        try:
            self._states[rank] = deepcopy(self.capture_state())
            self._rngs[rank] = deepcopy(self.capture_rng())
        except BaseException:
            self._poisoned = True
            raise
        self._active = None
        self._next += 1

    def optimizer_updated(self, optimizer_step):
        if (self._poisoned or self._active is not None or self._next != 2
                or type(optimizer_step) is not int or self._step != optimizer_step):
            raise ValueError('both logical stream backwards then one original optimizer update')
        self._previous_step = optimizer_step
        self._step = None
        self._next = 0

    def inspect(self, logical_rank):
        if self._active is not None or logical_rank not in self._states:
            raise ValueError('inactive owned logical stream only')
        return deepcopy(self._states[logical_rank]), deepcopy(self._rngs[logical_rank])
