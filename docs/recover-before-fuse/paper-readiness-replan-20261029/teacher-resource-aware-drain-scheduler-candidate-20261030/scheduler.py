"""Future scheduler candidate only. No process signals, Task APIs or numerical imports.

Resource admission must provide actual quota and host availability evidence.
A visible affinity set by itself is deliberately insufficient.
"""
import concurrent.futures
import math
import traceback


def admitted_width(*, requested, visible_CPUs, quota_chain, quota_visibility_complete,
                   available_CPU_budget, available_RAM, per_sequence_RAM_reserve,
                   available_disk, retained_disk_reserve, per_sequence_disk_peak):
    """Compute a prospective width from independently supplied current observations.

    No resource limit is set. CPU/RAM/disk values are admission observations.
    Unknown quota ancestry cannot be treated as an unlimited CPU allocation.
    """
    assert type(requested) is int and requested > 0
    assert type(visible_CPUs) is int and visible_CPUs > 0
    assert quota_visibility_complete is True, 'Actual ancestor quota evidence missing'
    assert quota_chain, 'No current cgroup quota evidence'
    caps = [float(visible_CPUs), float(available_CPU_budget)]
    for observed in quota_chain:
        quota, period = observed.split()
        assert int(period) > 0
        if quota != 'max':
            assert int(quota) > 0
            caps.append(int(quota) / int(period))
    assert math.isfinite(float(available_CPU_budget)) and available_CPU_budget > 0
    for value in [available_RAM, per_sequence_RAM_reserve, available_disk,
                  retained_disk_reserve, per_sequence_disk_peak]:
        assert type(value) is int and value >= 0
    assert per_sequence_RAM_reserve and per_sequence_disk_peak
    cpu = math.floor(min(caps))
    ram = available_RAM // per_sequence_RAM_reserve
    disk = max(0, available_disk-retained_disk_reserve) // per_sequence_disk_peak
    width = min(requested, cpu, ram, disk)
    assert width >= 1, 'No admissible concurrency'
    return dict(width=width, requested=requested, CPU_capacity=cpu, RAM_capacity=ram,
                disk_capacity=disk, no_limits_set=True, not_a_runtime_measurement=True)


def run_dynamic(rows, width, operation, drain_requested=lambda: False):
    """Keep original stop-on-failure semantics; drain never cancels in-flight work."""
    assert type(width) is int and width >= 1
    assert len({r['sequence_id'] for r in rows}) == len(rows)
    pending = iter(rows); active = {}; results = []; failures = []; launched = []
    draining = False
    drain_errors = []
    def check_drain():
        nonlocal draining
        if draining:
            return True
        try:
            requested = drain_requested()
            assert type(requested) is bool, "Drain observation must be explicit boolean"
            draining = requested
        except Exception:
            draining = True
            drain_errors.append(traceback.format_exc())
        return draining
    with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
        def fill():
            nonlocal draining
            if check_drain():
                draining = True
            while not failures and not draining and len(active) < width:
                # Recheck between launches: an operator request must not admit
                # a new future after this scheduling boundary observes it.
                if check_drain():
                    draining = True
                    return
                try:
                    row = next(pending)
                except StopIteration:
                    return
                launched.append(row['sequence_id'])
                active[pool.submit(operation, row)] = row['sequence_id']
        fill()
        while active:
            done, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                sid = active.pop(future)
                try:
                    results.append(future.result())
                except BaseException:
                    failures.append(dict(sequence_id=sid, traceback=traceback.format_exc()))
            fill()
    assert len(launched) == len(set(launched))
    unlaunched = [r['sequence_id'] for r in rows if r['sequence_id'] not in launched]
    complete = not failures and not drain_errors and not unlaunched and len(results) == len(rows)
    return dict(results=results, failures=failures, launched=launched, unlaunched=unlaunched,
                automatic_retry=False, in_flight_terminated=False, drain_observed=draining,
                full_requested_batch_completed=complete,
                drain_observation_errors=drain_errors,
                state='drain_observation_failed_preserved' if drain_errors else ('failed_preserved' if failures else ('completed' if complete else 'drained_partial_preserved')))
