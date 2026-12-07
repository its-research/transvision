# 0094 non-stopping diagnosis and candidate optimization plan

Status: proposal only. No running code, resource setting, input, budget, tolerance or task lifecycle changed.

Evidence at 2026-11-09 19:21 Asia/Shanghai:
- Trajectory reached 75/198 at 19:10:08.542. Action checks returned successfully before trajectory started; progress is printed only every 25 events.
- 10.039s /proc thread sample: parent main 5.28 CPU seconds, two workers 2.62 and 2.29 seconds; other workers mostly futex/pipe waits. Runnable scheduler delay for the active threads is below 1ms each.
- Prior fresh cgroup checks: cpu.max=max for container and ancestor, cpuset 0-15, no throttling, no OOM, negligible CPU pressure.
- Python call stacks were NOT obtained. perf_event_paranoid=4 and ptrace_scope=1; no security policy changes or process-stop signals were used. Wait channels alone do not identify the executing Python function.

Static boundaries verified:
- Only numeric.verify_candidate is distributed; original event, component and selection transitions remain serial.
- OrderedSelection.fill_window serially canonicalizes [index, record, context, config] and submits jobs. Context/config are transmitted per job; each worker repeats the complete input hash check.
- Results are consumed in original order via future.result(), and the rolling window is refilled after ordered consumption. A slow earlier candidate can delay later submissions. This is a mechanism, not yet a quantified bottleneck.

Priority 1: measure on a separate explicitly authorized comparison, never instrument this live run.
Record monotonic elapsed and process CPU for context deepcopy, canonicalization/hash, submit/pickling, ordered-result wait, worker decoding/cache and frozen numerical call. Record candidate count per selection, pending/completed work and time blocked on earliest result. Avoid double-counting nested timings. Preserve all candidate results and source-bound witness checks.

Priority 2: candidate optimizations, each conditional on measurements.
1. Reuse immutable canonical context/config bytes within one selection; derive exactly the same complete job hash bytes. Verify byte-for-byte equivalence including ordering, numbers and Unicode. No weakening of source/input checks.
2. Separate completion-driven replenishment from ordered result consumption; preserve the original numerical result exposure order, all assertions and bounded outstanding/result storage. No speculative work across dependent selections/events.
3. If transport cost dominates, evaluate a source-bound immutable context transport per selection rather than repeatedly sending full context; reject stale/mismatched identity. This needs its own full protocol and real-result validation.

Validation gates:
- Synthetic equivalence, identity-tamper rejection, failure propagation and original-order controls on 112.
- Original/optimized full 0087 six-check, factor and bytewise candidate-result comparison under unchanged 1e-8/1e-4, inputs and budgets.
- Report wall clock, parent+worker CPU, peak memory and phase timings. Shared-load timings remain diagnostic.
- No 80% speedup claim. No restart of 0094, no A100/teacher task modification. Any failed numerical attempt preserved and not automatically retried.
