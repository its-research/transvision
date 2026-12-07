"""Offline measurement of an explicitly supplied frozen real/synthetic call.

Never install this in a live tracker. This measures children(), not event latency
or four-rank throughput. Callers must retain the input/source provenance.
"""
import random
import statistics
import time

from threaded_factors import ThreadedRestrictedFactors


def measure(original, prefix, library, *, provenance, threads, repeats=5,
            seed=1337, factory=ThreadedRestrictedFactors):
    if not provenance or type(repeats) is not int or repeats < 3:
        raise ValueError('explicit provenance and at least three repeats required')
    threads = tuple(threads)
    if not threads or len(set(threads)) != len(threads):
        raise ValueError('nonempty unique thread candidates required')
    if any(type(t) is not int or not 1 <= t <= 64 for t in threads):
        raise ValueError('thread candidates must fit the existing native API')
    prefix = tuple(prefix)
    expected = original.children(prefix)
    expected_roots = tuple(original.roots(child) for child in expected)
    samples = []
    baseline_samples = []
    rng = random.Random(seed)
    for repetition in range(repeats):
        # Include the frozen implementation in the randomized timing order.
        # A one-thread native call is not a measurement of the Python baseline.
        order = [None, *threads]
        rng.shuffle(order)
        for thread_count in order:
            if thread_count is None:
                cpu_start = time.process_time()
                start = time.perf_counter()
                actual = original.children(prefix)
                wall_seconds = time.perf_counter() - start
                cpu_seconds = time.process_time() - cpu_start
                if actual != expected or tuple(original.roots(c) for c in actual) != expected_roots:
                    raise AssertionError('frozen baseline changed during measurement')
                baseline_samples.append(dict(repetition=repetition,
                                             wall_seconds=wall_seconds,
                                             process_CPU_seconds=cpu_seconds))
                continue
            # Fresh object for every sample: separate marshaling/constructor
            # expense from native call expense; do not reuse another arm's cache.
            setup_cpu_start = time.process_time()
            start = time.perf_counter()
            candidate = factory(original, library, thread_count)
            setup_seconds = time.perf_counter() - start
            setup_cpu_seconds = time.process_time() - setup_cpu_start
            cpu_start = time.process_time()
            start = time.perf_counter()
            actual = candidate.children(prefix)
            wall_seconds = time.perf_counter() - start
            cpu_seconds = time.process_time() - cpu_start
            if actual != expected:
                raise AssertionError('ordered children differ from frozen baseline')
            if tuple(candidate.roots(child) for child in actual) != expected_roots:
                raise AssertionError('child roots differ from frozen baseline')
            samples.append(dict(repetition=repetition, threads=thread_count,
                                setup_seconds=setup_seconds,
                                setup_process_CPU_seconds=setup_cpu_seconds,
                                wall_seconds=wall_seconds,
                                setup_plus_call_seconds=setup_seconds + wall_seconds,
                                setup_plus_call_process_CPU_seconds=setup_cpu_seconds + cpu_seconds,
                                process_CPU_seconds=cpu_seconds,
                                observed_native_workers=candidate.max_native_workers))
    return dict(provenance=provenance, seed=seed, repeats=repeats,
                prefix_depth=len(prefix), admitted_children=len(expected),
                samples=samples, baseline_samples=baseline_samples,
                median_baseline_call_seconds=statistics.median(
                    r['wall_seconds'] for r in baseline_samples),
                median_setup_plus_call_seconds={str(t): statistics.median(
                    r['setup_plus_call_seconds'] for r in samples if r['threads'] == t)
                    for t in threads},
                median_call_seconds={str(t): statistics.median(
                    r['wall_seconds'] for r in samples if r['threads'] == t)
                    for t in threads},
                ordered_children_and_roots_equal=True,
                scope='isolated supplied children call with fresh wrapper per sample',
                real_event_parity_qualified=False,
                full_replay_speedup_qualified=False,
                four_rank_thread_selection_qualified=False)
