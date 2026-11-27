"""Read-through caches and forward progress for one process on an immutable archive."""
from functools import lru_cache
import json
import os
import time

from replay_activation_charges import ComponentHistory


class RankSteps:
    def __init__(self, unit, rank, total):
        self.data = dict(unit=unit, rank=rank, pid=os.getpid(), component=None, event=None,
                         activations=0, total_activations=total, prefix_visits=0, materializations=0)
        self.last = 0.
        self.emit('start')

    def emit(self, phase):
        print('V2V_CHARGE_STEP '+json.dumps(dict(self.data,phase=phase)),flush=True)
        self.last = time.monotonic()

    def visit(self,key):
        self.data[key] += 1
        if self.data[key] % 1024 == 0 and time.monotonic()-self.last>=25:
            self.emit('working')

    def complete(self):
        self.data['activations'] += 1
        if self.data['activations']==1 or time.monotonic()-self.last>=25:
            self.emit('verified_activation')


class CachedComponent(ComponentHistory):
    def __init__(self, db, component, config, steps):
        super().__init__(db,component,config)
        self.steps=steps
        self._lookup_prefix=lru_cache(8192)(super()._prefix)
        self.work.lookup=lru_cache(256)(self.observation)
        self._score_rows=lru_cache(64)(self._read_score_rows)
        self.work.materialize=self._count_materializations(self.work.materialize)

    def _count_materializations(self, original):
        def counted(handle):
            result=original(handle)
            self.steps.visit('materializations')
            return result
        return counted

    def _prefix(self,handle):
        self.steps.visit('prefix_visits')
        return self._lookup_prefix(handle)

    def _read_score_rows(self, statement, args):
        return tuple(super().execute(statement,args))

    def execute(self,statement,args):
        return self._score_rows(statement,args)
