"""Bind CI counters from a verified rerun to one immutable production shard."""


def bind_counts(original, payload, rerun):
    identity = ('cohort', 'sequence', 'committed', 'total')
    if (original['error'] is not None or rerun['error'] is not None
            or original['committed'] != original['total']
            or any(original[key] != rerun[key] for key in identity)):
        raise ValueError('CI replay and production shard differ')
    if (payload['archive_sha256'] != original['archive_sha256']
            or payload['cohort'] != original['cohort'] or payload['sequence'] != original['sequence']
            or payload['events'] != original['total']):
        raise ValueError('production payload receipt differs')
    streams = {name: payload['files'][name] for name in ('predictions.jsonl', 'audit.jsonl')}
    if rerun['matched_original_streams'] != streams:
        raise ValueError('CI replay streams differ from production')
    calls, fallbacks = rerun['ci_calls'], rerun['ci_fallbacks']
    if type(calls) is not int or type(fallbacks) is not int or not 0 <= fallbacks <= calls:
        raise ValueError('invalid CI counters')
    return dict(cohort=original['cohort'], sequence=original['sequence'], events=original['total'],
                production_archive_sha256=original['archive_sha256'], ci_archive_sha256=rerun['archive_sha256'],
                production_task=original['task'], ci_task=rerun['task'], calls=calls, fallbacks=fallbacks)


def summarize_cohort(rows, group, receipt, replay_sha256):
    cohort = [row for row in rows if row['cohort'] == group]
    sequences = {row['sequence']: row for row in cohort}
    if (len(cohort) != 9 or len(sequences) != 9 or receipt['completed_events'] != 1993
            or set(receipt['completed_sequences']) != set(sequences)
            or sum(row['events'] for row in cohort) != 1993):
        raise ValueError('nine complete sequences required for CI summary')
    details = {}
    for sequence, row in sequences.items():
        production, ci = row['production'], row['ci']
        if not production or not ci:
            raise ValueError('missing production or CI readback')
        calls, fallbacks = ci['calls'], ci['fallbacks']
        if type(calls) is not int or type(fallbacks) is not int or not 0 <= fallbacks <= calls:
            raise ValueError('invalid per-sequence CI counters')
        details[sequence] = dict(events=row['events'], production=production, ci=ci)
    return dict(cohort=group, seed=1337, delay_us=group*100000, sequences=details,
                geometry_replay_receipt_sha256=replay_sha256,
                calls=sum(row['ci']['calls'] for row in cohort),
                fallbacks=sum(row['ci']['fallbacks'] for row in cohort))
