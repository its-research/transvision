"""Use a pinned V2V CI reference while retaining the frozen identity scorer."""
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import sys

from . import forest_tracking, persistent_forest, persistent_probabilistic_tracking, tracking_v2
from .detection_cache_v2 import sha_file


@contextmanager
def positive_size_ci(path, expected_sha256):
    if sha_file(path) != expected_sha256:
        raise ValueError('unexpected V2V CI reference source')
    name = tracking_v2.__package__ + '._paper_v2v_ci_reference'
    spec = spec_from_file_location(name, path)
    reference = module_from_spec(spec)
    sys.modules[name] = reference
    try:
        spec.loader.exec_module(reference)
        if inspect.getsource(reference.ci) != inspect.getsource(tracking_v2.ci):
            raise ValueError('the nominal CI path differs from the frozen scorer')
        sites = (forest_tracking, persistent_forest, persistent_probabilistic_tracking)
        original = tuple(site.ci for site in sites)
        counts = dict(calls=0, fallbacks=0)

        def fuse(left, left_cov, right, right_cov, weight):
            mean, covariance, fallback = reference.v2v_positive_size_ci(
                left, left_cov, right, right_cov, weight)
            counts['calls'] += 1
            counts['fallbacks'] += int(fallback)
            return mean, covariance

        for site in sites:
            site.ci = fuse
        try:
            yield counts
        finally:
            for site, ci in zip(sites, original, strict=True):
                site.ci = ci
    finally:
        del sys.modules[name]
