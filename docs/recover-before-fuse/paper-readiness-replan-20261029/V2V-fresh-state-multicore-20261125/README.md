# V2V CPU multicore acceptance change — 2026-11-25

At 15:15:04 Asia/Shanghai, all nine units were observed making numerical progress
with four distinct child PIDs per unit (36 CPU processes total). All three old
serial batches were stopped. The complete unit0 qualification passed in
1,137.95 seconds; its largest absolute error was 8.185452315956354e-12.
`cutover-complete.json` binds the final observation, task IDs and PID evidence.
Independent per-unit acceptance results remain pending.

Scope: the user requested CPU multicore execution for the nine outstanding
independent fresh-state checks. The global 81-unit goal remains paused. All
remote operations use ClearML; SSH and the previously stopped inspection task
are excluded.

## Execution and numerical contract

Each unit uses four spawned CPU processes. Each process keeps its actual BLAS
thread count at one. Only the two top-level state/event queries are partitioned;
each process retains complete access to the immutable history. The frozen
numerical oracle, per-value comparisons and `atol=rtol=1e-8` remain unchanged.

The coordinator independently counts state, event and prediction rows by rank,
requires exact complete coverage and rejects missing/duplicate ranks or failed
children. Receipts bind source hashes, database hashes before/after, four
distinct PIDs, actual BLAS interfaces and thread counts, and per-rank results.

The production wrapper requires the new complete unit0 control proof in addition
to the original historical qualification. The control covers 340,873 states,
147 events and 17,544 predictions. Its task is
`f7a17ab3dc4847189c1829f815079da3`. Queue/heartbeat alone is not a pass.

## Running replacement groups

| Units | Target worker | CPU processes |
| --- | --- | --- |
| 14, 41 | 10.100.34.130-5090:gpu0,1,2,3 | 8 |
| 50, 59, 68 | 10.100.34.130-5090:gpu4,5,6,7 | 12 |
| 5, 23, 32, 77 | 10.100.34.18-A100:gpu0,1,2,3 | 16 |

These task slots host CPU checks; no GPU numerical computation is requested.
The new tasks are respectively `9ff689b7ff834522b502f16eb06acee9`,
`b51bb4f6677c4b64834ceca25ed6d6b9`, and `b40ecd54ae024640a8c13eb451573ce0`.
Unit53's accepted receipt and original task remain preserved. Unit41 retains its
corrected producer/readback. Unit14 retains the frozen-member expansion adapter
and its subsequent causal and conditional-action checks.

Runtime admission requires `4 * units` CPU slots, `(4 + 32 * units) GiB` available
memory, the original native disk admission, and enough space for all archived
databases plus 48 GiB reserve. The PAIR moves off the smaller-memory 2080 Ti
host; it must show four real child PIDs per unit before its old task is stopped.

## Evidence and execution records

- `control-task.json`: separately pinned control task and numerical sources.
- `cpu4-qualification.json` and `cpu4-qualification-ref.json`: exact registered
  control receipt bytes and their task/key/size/SHA binding, produced only after
  successful completed-task readback.
- `cpu4-batches.json`: generated replacement source pins, runtime route pins and
  retained source bindings.
- `cutover-tasks.json`, `cutover-journal.jsonl`, `cutover-started-*.json`: concrete
  new tasks, explicit transitions and live per-unit PID evidence, when produced.

Implementation validation: eleven synthetic engine tests and four synthetic
qualification-metadata tests passed. Batch construction, exclusion handling and
real-time log forwarding were checked with synthetic inputs. These engineering
tests do not replace complete unit0 qualification or per-unit independent
acceptance. No production coverage increase follows from this CPU change alone.

The frozen serial join also binds the old entry/source IDs. New CPU4 receipts
therefore require the explicit `cpu4_join_candidate.py` routing and qualification
branch before source joining. Never dispatch an old join against substituted
receipt IDs or mark the six-check join complete based on CPU4 startup.
The local handoff/collector integration has been applied and verified in read-only
mode. It preserves the completed unit53 registration; no join was dispatched and
no coverage index was increased during this change.
