"""Explicit opt-in; fail closed on missing native library or invalid thread budget."""
import os
from .threaded_factors import ThreadedRestrictedFactors

def wrap_action_factors(factors):
    library = os.environ.get('RBF_THREADED_ACTION_LIBRARY')
    threads = os.environ.get('RBF_THREADED_ACTION_THREADS')
    if library is None and threads is None:
        return factors
    if not library or threads is None:
        raise RuntimeError('native library and thread budget must both be explicit')
    count = int(threads)
    if str(count) != threads or not 1 <= count <= 4:
        raise ValueError('qualified candidate supports 1..4 threads per rank')
    return ThreadedRestrictedFactors(factors, library, count)
