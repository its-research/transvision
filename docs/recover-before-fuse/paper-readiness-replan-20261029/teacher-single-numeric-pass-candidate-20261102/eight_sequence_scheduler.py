"""Whole-sequence scheduler only. No environment mutation or Task action on import.

The source-locked outer bootstrap supplies admitted rows and operations. This
module does not establish input, physical-resource or scientific qualification.
"""
import concurrent.futures
import traceback


def run_dynamic(rows, width, operation):
    """No prequeued futures: failure prevents further dispatch; in-flight finish."""
    assert width >= 1 and len({r['sequence_id'] for r in rows}) == len(rows)
    pending = iter(rows); active = {}; results = []; failures = []; launched = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
        def fill():
            while not failures and len(active) < width:
                try:
                    row = next(pending)
                except StopIteration:
                    return
                launched.append(row['sequence_id'])
                active[pool.submit(operation, row)] = row['sequence_id']
        fill()
        while active:
            done, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            # Inspect the entire completed set before filling, including failures.
            for future in done:
                sid = active.pop(future)
                try:
                    results.append(future.result())
                except BaseException:
                    failures.append(dict(sequence_id=sid, traceback=traceback.format_exc()))
            fill()
    assert len(launched) == len(set(launched))
    return dict(results=results, failures=failures, launched=launched,
                unlaunched=[r['sequence_id'] for r in rows if r['sequence_id'] not in launched],
                automatic_retry=False, in_flight_terminated=False)
