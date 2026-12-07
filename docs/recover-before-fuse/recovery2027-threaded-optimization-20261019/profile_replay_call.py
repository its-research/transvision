"""Opt-in diagnostic only. Never patch or attach to an existing replay process."""
import cProfile
import datetime
import json
import pathlib
import pstats
import time


def profile_call(call, *, output, event_id, event_index, arm):
    """Run exactly one unchanged call; preserve its return value or exception.

    Caller must replay the full preceding history and verify predictions/audits.
    cProfile observes this Python thread, not native worker internals. Its times
    include instrumentation overhead and must not qualify production speedup.
    """
    output = pathlib.Path(output)
    # Reserve output before the call so a repeated diagnostic cannot overwrite it.
    with output.open('x') as stream:
        profile = cProfile.Profile()
        started = datetime.datetime.now(datetime.timezone.utc).isoformat()
        start = time.monotonic()
        outcome = 'raised'
        exception_type = None
        try:
            result = profile.runcall(call)
            outcome = 'returned'
            return result
        except BaseException as error:
            exception_type = type(error).__name__
            raise
        finally:
            elapsed = time.monotonic() - start
            stats = pstats.Stats(profile)
            functions = []
            for (filename, line, name), (primitive, total, own, cumulative, callers) in stats.stats.items():
                functions.append({'file': filename, 'line': line, 'function': name,
                                  'primitive_calls': primitive, 'total_calls': total,
                                  'self_seconds': own, 'cumulative_seconds': cumulative})
            functions.sort(key=lambda row: (-row['cumulative_seconds'], row['file'], row['line']))
            json.dump({'started_at': started, 'event_id': event_id, 'event_index': event_index,
                       'arm': arm, 'outcome': outcome, 'exception_type': exception_type,
                       'instrumented_wall_seconds': elapsed, 'functions': functions,
                       'thread_scope': 'calling Python thread only; native workers not independently profiled',
                       'timing_scope': 'diagnostic attribution; instrumented timings are not speedup qualification',
                       'scientific_acceptance': False}, stream, indent=2, allow_nan=False)
            stream.write('\n')
