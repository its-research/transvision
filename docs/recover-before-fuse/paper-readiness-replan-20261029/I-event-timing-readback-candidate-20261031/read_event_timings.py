"""Read frozen paper-runtime event timings; never execute replay or certify I1.

Each receipt and schedule needs an externally supplied SHA. All event rows are
read, without dropping a warm-up prefix. The measured interval is stream.step:
output JSONL writes, initial setup and final close/hash/report work are outside
that interval. An inverse sum of these intervals is NOT process throughput.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def read_bound(path, expected):
    path = Path(path).absolute()
    need(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink input')
    need(type(expected) is str and len(expected) == 64, 'explicit SHA required')
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    need(identity(before) == identity(after), 'input changed while reading')
    need(hashlib.sha256(raw).hexdigest() == expected, 'input SHA differs')
    return raw, dict(path=str(path), bytes=len(raw), sha256=expected)


def frozen_latency_helper():
    contract = decode((HERE / 'source-contract.json').read_bytes())
    pin = contract['existing_latency_helper']
    raw, _ = read_bound(pin['path'], pin['sha256'])
    namespace = {'__name__': 'frozen_native_latency_reader', '__file__': pin['path']}
    exec(compile(raw, pin['path'], 'exec'), namespace)
    return namespace['latency_summary'], pin


def read_cohort(root, receipt_sha, schedule, schedule_sha):
    root = Path(root).absolute()
    raw, receipt_ref = read_bound(root / 'receipt.json', receipt_sha)
    receipt = decode(raw)
    need(receipt.get('kind') == 'rbf_paper_replay_receipt_v1'
         and receipt.get('status') == 'software_replay_completed', 'incomplete or unknown replay')
    need(type(receipt.get('fixture')) is bool, 'explicit fixture status required')
    raw, schedule_ref = read_bound(schedule, schedule_sha)
    events = [decode(line) for line in raw.splitlines()]
    need(events and all(type(e) is dict for e in events), 'nonempty complete schedule required')
    keys = [(e['sequence_id'], e['event_id']) for e in events]
    need(len(set(keys)) == len(keys), 'duplicate event identity')
    source_refs = {'receipt': receipt_ref, 'schedule': schedule_ref}
    values = {}
    for name in ('plan.json', 'timings.json', 'resources.json'):
        raw, source_refs[name] = read_bound(root / name, receipt['files'][name])
        values[name] = decode(raw)
    plan, timings, resources = (values[n] for n in ('plan.json', 'timings.json', 'resources.json'))
    need(plan.get('kind') == 'rbf_paper_replay_v1', 'unknown replay plan')
    contract = decode((HERE / 'source-contract.json').read_bytes())
    for name, pin in contract['measurement_source_definitions'].items():
        need(plan['source_sha256'].get(name) == pin['sha256'], 'unreviewed timing producer source')
        read_bound(pin['path'], pin['sha256'])
    need(type(receipt.get('completed_events')) is int and type(plan.get('expected_events')) is int
         and receipt['completed_events'] == plan['expected_events'] == len(events), 'event count differs')
    need(plan['events_sha256'] == hashlib.sha256(canonical(events)).hexdigest(), 'schedule differs')
    sequences = sorted({key[0] for key in keys})
    need(plan['expected_sequences'] == receipt['completed_sequences'] == sequences, 'sequence cohort differs')
    need(plan['fixture'] is receipt['fixture'], 'fixture provenance differs')
    need(type(timings) is list and len(timings) == len(events), 'incomplete timing rows')
    for index, row in enumerate(timings):
        need(type(row) is dict and set(row) == {'event', 'seconds'}, 'unexpected timing fields')
        need(type(row['event']) is int and row['event'] == index, 'missing, duplicated or reordered event timing')
        need(type(row['seconds']) in (int, float) and math.isfinite(row['seconds'])
             and row['seconds'] >= 0, 'invalid elapsed seconds')
    need(resources.get('kind') == 'rbf_resource_vector_v1', 'unknown resource scope')
    legacy = resources['latency']
    need(type(legacy.get('events')) is int and legacy['events'] == len(events), 'resource cohort differs')
    need(legacy.get('warmup_removed') is False
         and legacy.get('scope') == 'complete_stream_step_including_scoring_replay_and_sql_commit',
         'timing interval or warm-up selection differs')
    helper, helper_ref = frozen_latency_helper()
    summary = helper([row['seconds'] for row in timings])
    summary['events_per_summed_step_second'] = summary.pop('frames_per_scope_second')
    summary['events'] = summary.pop('count')
    # Preserve historical summaries as evidence, never use them in place of raw
    # rows or reinterpret their numeric roundoff as a scientific tolerance.
    diagnostic = {k: dict(recorded=legacy[k], independently_recomputed=summary[k])
                  for k in ('p50_seconds', 'p95_seconds', 'maximum_seconds')}
    identity = {k: plan[k] for k in ('protocol', 'configuration', 'cache_sha256', 'model_binding',
                                    'scorer_signature', 'events_sha256', 'source_sha256', 'fixture')}
    return dict(kind='paper_runtime_complete_event_timing_readback_candidate_v1', sources=source_refs,
                existing_frozen_latency_helper=helper_ref, repeated_run_identity=identity,
                timing=summary, legacy_quantile_diagnostic=diagnostic,
                timing_scope='stream.step including scoring/replay/SQL commit; excludes JSONL emission/setup/final close and hashing',
                warmup_rows_removed=0, process_wall_seconds=None, process_CPU_seconds=None,
                process_throughput_events_per_second=None,
                raw_timing_coverage_read_back=True, independent_numerical_results_accepted=False,
                physical_isolation_accepted=False, full_memory_and_recomputation_cost_accepted=False,
                formal_I1_or_paper_accepted=False)


def summarize_repetitions(reports):
    need(type(reports) is list and len(reports) >= 3, 'at least three full timing repetitions required')
    need(all(r.get('kind') == 'paper_runtime_complete_event_timing_readback_candidate_v1'
             and r.get('raw_timing_coverage_read_back') is True for r in reports), 'complete timing readbacks required')
    need(len({r['sources']['receipt']['sha256'] for r in reports}) == len(reports), 'reused attempt is not a repeat')
    need(all(r['repeated_run_identity'] == reports[0]['repeated_run_identity'] for r in reports),
         'mixed input, configuration, seed/model, schedule or source in repetitions')
    fields = ('total_seconds', 'p50_seconds', 'p95_seconds', 'p99_seconds', 'maximum_seconds',
              'events_per_summed_step_second')
    result = {}
    for field in fields:
        values = [r['timing'][field] for r in reports]
        result[field] = (dict(mean=statistics.mean(values), sample_standard_deviation=statistics.stdev(values))
                         if all(v is not None for v in values) else None)
    return dict(repetitions=len(reports), per_repeat_summary_statistics=result,
                quantile_statistics_are_not_pooled_event_quantiles=True,
                independent_timing_attempts_not_proof_of_host_isolation=True,
                physical_isolation_accepted=False, formal_I1_or_paper_accepted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--schedule-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists(), 'preserve existing result')
    result = read_cohort(args.replay, args.receipt_sha256, args.schedule, args.schedule_sha256)
    with args.output.open('xb') as handle:
        handle.write(canonical(result) + b'\n')


if __name__ == '__main__':
    main()
