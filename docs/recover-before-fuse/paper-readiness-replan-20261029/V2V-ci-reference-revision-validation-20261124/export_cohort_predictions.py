"""Locate the immutable archive for each entry in the accepted coverage index."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from join_216_stage import SSH

from collect_revised_coverage import CoverageReader, ROOT

OUT = Path('/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation')
INDEX = json.loads((ROOT/'revised-coverage-index.json').read_bytes())


def locate(unit):
    row = INDEX['joined'][unit]
    assert row['unit']==unit
    raw = (ROOT/row['proof']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row['sha256']
    proof = json.loads(raw)
    if 'producer' in proof:
        archive, producer = proof['archive'], proof['producer']
    else:
        spec = json.loads((ROOT/f'resumed-activation-inputs/unit{unit}.json').read_bytes())
        archive = spec['archive']
        producer = archive['task']
        assert spec['database']['sha256']==row['database_sha256']
    c=CoverageReader()
    artifacts = c.get_task(producer)['execution']['artifacts']
    art, = [a for a in artifacts if a['hash']==archive['sha256']]
    assert art['content_size']==archive['bytes']
    assert urlsplit(art['uri']).netloc in {'10.100.34.118:8081','10.100.35.118:8081'}
    return c, art, row
