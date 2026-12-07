"""Stage a read-back production shard for the nine-sequence assembler."""
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from assemble_native_sequence_replay import TRACKING_FILES, load_shard
from collect_native_m1 import file_digest


def stage_shard(archive, destination, row, events):
    sequence = row['sequence']
    pin = row['production']['archive_sha256']
    if file_digest(archive) != pin:
        raise ValueError('production archive differs from inventory')
    target = destination / pin
    destination.mkdir(parents=True, exist_ok=True)
    if target.exists():
        load_shard(sequence, target, events)
        return target
    names = {*TRACKING_FILES, 'receipt.json', 'sequence-0.sqlite'}
    with TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)/'shard'
        stage.mkdir()
        with tarfile.open(archive, 'r|gz') as tar:
            for member in tar:
                path = Path(member.name)
                if path.parent != Path('output') or path.name not in names:
                    continue
                if not member.isfile():
                    raise ValueError('expected regular sequence file')
                with tar.extractfile(member) as src, (stage/path.name).open('xb') as dst:
                    shutil.copyfileobj(src, dst)
        load_shard(sequence, stage, events)
        stage.rename(target)
    return target


def stage_resumed(root, row, events):
    import json
    from collect_native_m1 import canonical

    group, sequence = row['cohort'], row['sequence']
    joined_path = root/f'geometry-resumed-{group}-timings-ci.json'
    resources = root/f'geometry-resumed-{group}-resources.json'
    prod = row['production']
    if file_digest(joined_path) != row['ci']['binding_sha256'] or file_digest(resources) != prod['resource_sha256']:
        raise ValueError('resumed sequence inputs changed')
    joined = json.loads(joined_path.read_bytes())
    sources = {}
    for name, pin in joined['sources'].items():
        path = root/name
        if path.parent != root or file_digest(path) != pin:
            raise ValueError('resumed sequence source changed')
        sources[name] = json.loads(path.read_bytes())
    prefix, = (r for r in sources.values() if r.get('scope') == 'prefix')
    tail, = (r for r in sources.values() if r.get('scope') == 'final_32_events')
    if tail['sequence'] != sequence or tail['group'] != group or tail['archive_sha256'] != prod['archive_sha256']:
        raise ValueError('final checkpoint differs from production binding')
    destination = root/'geometry-assembly-shards'
    destination.mkdir(exist_ok=True)
    target = destination / tail['archive_sha256']
    if target.exists():
        load_shard(sequence, target, events)
        return target
    with TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)/'shard'
        stage.mkdir()
        for label, pin, name in [('geometry-validation', prefix['original_archive_sha256'], 'plan.json'),
                                  ('member-spans-complete', tail['archive_sha256'], 'sequence-0.sqlite')]:
            archive = root/f'{label}-{group}-{pin}.tar.gz'
            if file_digest(archive) != pin:
                raise ValueError('resumed source archive changed')
            with tarfile.open(archive) as tar, tar.extractfile('output/'+name) as src, (stage/name).open('xb') as dst:
                shutil.copyfileobj(src, dst)
        if file_digest(stage/'sequence-0.sqlite') != tail['database_sha256']:
            raise ValueError('final sequence database changed')
        for name in ('predictions.jsonl', 'audit.jsonl'):
            shutil.copyfile(root/tail['full_streams_directory']/name, stage/name)
            if file_digest(stage/name) != tail['full_streams'][name]:
                raise ValueError('resumed stream changed')
        (stage/'timings.json').write_bytes(canonical(joined['timings']))
        shutil.copyfile(resources, stage/'resources.json')
        receipt = dict(kind='rbf_paper_replay_receipt_v1', status='software_replay_completed',
                       fixture=False, completed_events=len(events), completed_sequences=[sequence],
                       databases={sequence: dict(path='sequence-0.sqlite', sha256=tail['database_sha256'])},
                       files={name: file_digest(stage/name) for name in TRACKING_FILES},
                       full_dataset_verified=False, paper_results_verified=False,
                       peak_rss_native_units=tail['peak_rss_native_units'], peak_rss_scope=tail['peak_rss_scope'],
                       segment_sources=joined['sources'])
        (stage/'receipt.json').write_bytes(canonical(receipt))
        load_shard(sequence, stage, events)
        stage.rename(target)
    return target
