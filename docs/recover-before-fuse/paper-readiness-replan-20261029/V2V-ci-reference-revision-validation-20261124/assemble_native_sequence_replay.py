"""Assemble independently completed sequence replays in the original event order."""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from transvision.models.event_track_v2x.detection_cache_v2 import canonical, sha_file
from transvision.models.event_track_v2x.paper_resources import summarize


TRACKING_FILES = ('plan.json','predictions.jsonl','audit.jsonl','timings.json','resources.json')
SHARD_FIELDS = ('events_sha256','expected_events','expected_sequences')


def event_digest(events):
    return hashlib.sha256(canonical(events)).hexdigest()


def load_shard(sequence, folder, expected_events):
    receipt = json.loads((folder/'receipt.json').read_bytes())
    if (receipt['kind']!='rbf_paper_replay_receipt_v1'
            or receipt['status']!='software_replay_completed'
            or receipt['completed_sequences']!=[sequence]
            or receipt['completed_events']!=len(expected_events)
            or set(receipt['databases'])!={sequence}
            or set(receipt['files'])!=set(TRACKING_FILES)):
        raise ValueError('complete one-sequence receipt required')
    for name,pin in receipt['files'].items():
        if sha_file(folder/name)!=pin:
            raise ValueError('sequence replay file digest differs')
    plan = json.loads((folder/'plan.json').read_bytes())
    if (plan['kind']!='rbf_paper_replay_v1' or plan['fixture'] is not receipt['fixture']
            or plan['events_sha256']!=event_digest(expected_events)
            or plan['expected_events']!=len(expected_events)
            or plan['expected_sequences']!=[sequence]):
        raise ValueError('sequence replay schedule differs')
    entry = receipt['databases'][sequence]
    database = folder/entry['path']
    if (database.parent!=folder or database.is_symlink()
            or sha_file(database)!=entry['sha256']):
        raise ValueError('sequence state database differs')
    timings = json.loads((folder/'timings.json').read_bytes())
    if (len(timings)!=len(expected_events) or [row['event'] for row in timings]!=list(range(len(timings)))
            or any(type(row['seconds']) not in (float,int) or not math.isfinite(row['seconds'])
                   or row['seconds']<0 for row in timings)):
        raise ValueError('sequence timing events differ')
    return plan,receipt,database,timings


def peak_memory_summary(shards):
    measurements = {}
    for sequence, receipt in shards.items():
        peak = receipt['peak_rss_native_units']
        scope = receipt['peak_rss_scope']
        if type(peak) is not int or peak < 0 or not isinstance(scope, str) or not scope:
            raise ValueError('invalid process peak measurement')
        measurements[sequence] = dict(peak_rss_native_units=peak, peak_rss_scope=scope)
    maximum = max(item['peak_rss_native_units'] for item in measurements.values())
    if all(item['peak_rss_scope'] == 'process_lifetime_not_isolated_method' for item in measurements.values()):
        return dict(peak_rss_native_units=maximum, peak_rss_scope='largest_single_shard_process_peak')
    return dict(peak_rss_native_units=maximum, peak_rss_scope='largest_reported_process_peak',
                peak_rss_by_sequence=measurements)


def common_plan(plan, sequence, admission_bytes, shard_roots):
    fields = {k:v for k,v in plan.items() if k not in SHARD_FIELDS}
    if admission_bytes is None:
        return fields
    admission = json.loads(admission_bytes)
    root = Path(shard_roots[sequence])
    if not root.is_absolute():
        raise ValueError('absolute recorded worker root required')
    for record in admission.values():
        relative = Path(record['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('relative frozen admission path required')
        record['path'] = str(root/relative)
    relocated = hashlib.sha256(json.dumps(admission,sort_keys=True).encode()).hexdigest()
    binding = dict(fields['model_binding'])
    nominal = dict(binding['nominal_schedule_binding'])
    if nominal['admission_sha256'] != relocated:
        raise ValueError('shard admission differs from recorded relocation')
    nominal['admission_sha256'] = hashlib.sha256(admission_bytes).hexdigest()
    binding['nominal_schedule_binding'] = nominal
    fields['model_binding'] = binding
    return fields


def assemble(events, shards, output, *, admission_bytes=None, shard_roots=None):
    events = list(events)
    source_events = {}
    for event in events:
        source_events.setdefault(event['sequence_id'],[]).append(event)
    if not source_events or source_events.keys()!=shards.keys():
        raise ValueError('exact shard/sequence coverage required')
    output = Path(output).absolute()
    if not output.parent.is_dir() or output.exists() or any(p.is_symlink() for p in (output,*output.parents)):
        raise ValueError('new output in a regular directory required')
    accepted = {sequence:load_shard(sequence,Path(shards[sequence]),group)
                for sequence,group in source_events.items()}
    if (admission_bytes is None) != (shard_roots is None) or (
            shard_roots is not None and set(shard_roots) != set(shards)):
        raise ValueError('admission bytes and recorded roots for every shard required')
    plans = {canonical(common_plan(part[0],sequence,admission_bytes,shard_roots))
             for sequence,part in accepted.items()}
    if len(plans)!=1:
        raise ValueError('sequence replay provenance differs')
    plan = json.loads(plans.pop())
    plan.update(events_sha256=event_digest(events),expected_events=len(events),
                expected_sequences=sorted(source_events))

    with TemporaryDirectory(dir=output.parent,prefix='.replay-assembly-') as scratch, ExitStack() as stack:
        staging = Path(scratch)/'ready'
        staging.mkdir()
        streams = {sequence:[stack.enter_context((Path(shard)/filename).open('rb'))
                             for filename in ('predictions.jsonl','audit.jsonl')]
                   for sequence,shard in shards.items()}
        timings = []
        offsets = Counter()
        hashes = {seq:[hashlib.sha256(),hashlib.sha256()] for seq in source_events}
        with (staging/'predictions.jsonl').open('xb') as p,(staging/'audit.jsonl').open('xb') as a:
            for index,event in enumerate(events):
                seq = event['sequence_id']
                pred_stream,audit_stream = streams[seq]
                prediction, audit = pred_stream.readline(),audit_stream.readline()
                if not prediction or not audit:
                    raise ValueError('sequence replay stream ended early')
                pred, attestation = json.loads(prediction),json.loads(audit)
                if (pred['sequence_id']!=seq or attestation['sequence_id']!=seq
                        or pred['frame_id']!=event['frame_id'] or attestation['event_id']!=event['event_id']
                        or pred['box_reference_timestamp_us']!=event['reference_us']
                        or pred['decision_timestamp_us']!=event['decision_us']):
                    raise ValueError('sequence replay event order differs')
                p.write(prediction)
                a.write(audit)
                hashes[seq][0].update(prediction)
                hashes[seq][1].update(audit)
                timing = accepted[seq][3][offsets[seq]]
                timings.append(dict(event=index,seconds=timing['seconds']))
                offsets[seq] += 1
        if any(stream.readline() for pair in streams.values() for stream in pair):
            raise ValueError('extra sequence replay records')
        for sequence,pair in hashes.items():
            for filename,h in zip(('predictions.jsonl','audit.jsonl'),pair,strict=True):
                if h.hexdigest()!=accepted[sequence][1]['files'][filename]:
                    raise ValueError('sequence replay changed while assembling')

        databases = {}
        for i,(sequence,(_,receipt,source,_)) in enumerate(accepted.items()):
            destination = staging/f'sequence-{i}.sqlite'
            shutil.copyfile(source,destination)
            pin = receipt['databases'][sequence]['sha256']
            if sha_file(destination)!=pin:
                raise ValueError('assembled state database differs')
            databases[sequence] = dict(path=destination.name,sha256=pin)
        (staging/'plan.json').write_bytes(canonical(plan))
        (staging/'timings.json').write_bytes(canonical(timings))
        (staging/'resources.json').write_bytes(canonical(summarize(staging,databases,timings)))
        receipt = dict(kind='rbf_paper_replay_receipt_v1',status='software_replay_completed',
            fixture=plan['fixture'],completed_events=len(events),completed_sequences=sorted(databases),
            databases=databases,full_dataset_verified=False,paper_results_verified=False,
            **peak_memory_summary({seq: item[1] for seq, item in accepted.items()}),
            files={name:sha_file(staging/name) for name in TRACKING_FILES})
        (staging/'receipt.json').write_bytes(canonical(receipt))
        staging.rename(output)
    return receipt
