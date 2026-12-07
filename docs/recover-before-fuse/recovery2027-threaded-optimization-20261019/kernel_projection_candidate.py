"""Isolated candidate only; not installed into any running or production runtime.

Cache at most one immutable prefix projection per HistoryRestriction instance.
The caller must create a fresh restriction at each activation, as the frozen
recovery-off store does. No search, support, action, or memory cap is changed.
"""
import weakref

def projected_kernel_choice(restriction, kernel, handle, root):
    depth = kernel._prefix(handle).depth
    # Weak ownership avoids both id reuse and a kernel/restriction cycle.
    previous = getattr(restriction, '_projection_candidate', None)
    if previous is not None:
        owner, prior_handle, prior_depth, clauses, allowed = previous
        if owner() is kernel and prior_handle == handle and prior_depth == depth and clauses is restriction.clauses:
            return allowed is None or root in allowed
    allowed = None
    for indices, variants in restriction.clauses:
        if depth not in indices:
            continue
        projected = [(j, kernel._prefix(kernel.ancestor(handle, i + 1)).root)
                     for j, i in enumerate(indices) if i < depth]
        position = indices.index(depth)
        allowed = frozenset(v[position] for v in variants
                            if all(v[j] == value for j, value in projected))
        break
    restriction._projection_candidate = (weakref.ref(kernel), handle, depth, restriction.clauses, allowed)
    return allowed is None or root in allowed
