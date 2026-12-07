"""Rebuild resource vectors from independently read-back resumed geometry shards."""
import json
import os
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_native_m1 import canonical, file_digest
from transvision.models.event_track_v2x.paper_resources import summarize


def build(directory, group, joined):
    records = {}
    for name, pin in joined['sources'].items():
        path = directory / name
        if path.parent != directory or file_digest(path) != pin:
            raise ValueError('source readback differs from timing merge')
        records[name] = json.loads(path.read_bytes())
    tail, = (r for r in records.values() if r.get('scope') == 'final_32_events')
    prefix, = (r for r in records.values() if r.get('scope') == 'prefix')
    seq = tail['sequence']
    timings = joined['timings']
    if (joined['group'] != group or tail['group'] != group or prefix['sequence'] != seq
            or tail['committed'] != 310 or [r['event'] for r in timings] != list(range(310))):
        raise ValueError('incomplete resumed sequence')
    original = directory / f"geometry-validation-{group}-{prefix['original_archive_sha256']}.tar.gz"
    complete = directory / f"member-spans-complete-{group}-{tail['archive_sha256']}.tar.gz"
    if file_digest(original) != prefix['original_archive_sha256'] or file_digest(complete) != tail['archive_sha256']:
        raise ValueError('source archive differs from readback')
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for archive, name in ((original, 'plan.json'), (complete, 'sequence-0.sqlite')):
            with tarfile.open(archive) as tar, tar.extractfile('output/' + name) as src, (stage/name).open('xb') as dst:
                shutil.copyfileobj(src, dst)
        audit = directory / tail['full_streams_directory'] / 'audit.jsonl'
        if file_digest(audit) != tail['full_streams']['audit.jsonl']:
            raise ValueError('resumed audit stream changed')
        os.link(audit, stage/'audit.jsonl')
        databases = {seq: dict(path='sequence-0.sqlite', sha256=tail['database_sha256'])}
        return summarize(stage, databases, timings)
