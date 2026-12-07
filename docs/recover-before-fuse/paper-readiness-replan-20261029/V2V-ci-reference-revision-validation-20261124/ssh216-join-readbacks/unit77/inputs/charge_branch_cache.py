"""Cache immutable root histories for the two pinned resumed forest implementations."""
from collections import OrderedDict
from functools import lru_cache
from types import SimpleNamespace

from charge_rank_steps import CachedComponent


class SingleRoot:
    """Run the frozen score/age filter on exactly one already identified root."""
    def __init__(self, component):
        self.component = component
        self.db = component
        self.config = component.config

    def _prefix(self, handle):
        return SimpleNamespace(root=self.component._prefix(handle).root, parent_handle=None)


class ReusedBranches(CachedComponent):
    def __init__(self, db, component, config, steps):
        super().__init__(db, component, config, steps)
        self.branches = OrderedDict()
        self.checked = set()
        self.one_root = SingleRoot(self)
        self.selected_root = lru_cache(maxsize=8192)(self._selected_root)

    def remember(self, handle, roots):
        self.branches[handle] = dict(roots)
        self.branches.move_to_end(handle)
        if len(self.branches) > 24:
            self.branches.popitem(last=False)

    def latest(self, handle):
        cursor = handle
        suffix = []
        while cursor and cursor not in self.branches:
            p = self._prefix(cursor)
            suffix.append((p.root, cursor))
            cursor = p.parent_handle
        roots = {}
        if cursor:
            self.branches.move_to_end(cursor)
            roots = self.branches[cursor]
        if suffix:
            roots = roots.copy()
            # Walking oldest to newest makes each root retain its newest handle.
            for index, (root, current) in enumerate(reversed(suffix)):
                roots[root] = current
                if len(suffix) - index in (2, 65):
                    self.remember(current, roots)
            self.remember(handle, roots)
        return roots

    def _selected_root(self, select, handle, stamp, filters):
        selected = tuple(select(self.one_root, handle, stamp))
        if selected not in ((), (handle,)):
            raise ValueError('Single-root gate returned an unrelated handle')
        return bool(selected)

    def check_activation(self, stamp, row, select, cached):
        state = self.config.state
        filters = (state.survival_per_second, state.birth_score, state.prune_score, state.max_age_us)

        def select_branch(component, handle, reference):
            roots = self.latest(handle)
            result = tuple(h for _, h in sorted(roots.items())
                           if self.selected_root(select, h, reference, filters))
            # Verify the first used branch of each component/configuration against
            # the unchanged production traversal before using the accelerated path.
            scope = (select, filters)
            if scope not in self.checked:
                if result != tuple(select(component, handle, reference)):
                    raise ValueError('Cached selection differs from frozen traversal')
                self.checked.add(scope)
            return result

        super().check_activation(stamp, row, select_branch, cached)
