"""On the archive host, verify accepted bytes and project fields consumed by native export."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tarfile
import tempfile
import urllib.request

base = Path('/mnt/data/recover-before-fuse/V2V-nine-cohort-export')
base.mkdir(exist_ok=True)
job = json.load(sys.stdin)
unit = job['unit']
out = base/f'unit{unit}.jsonl.gz'
receipt = base/f'unit{unit}.json'


def copy_verify(reader, path, expected):
    digest = hashlib.sha256()
    with path.open('wb') as f:
        while block := reader.read(4 << 20):
            digest.update(block)
            f.write(block)
    return digest.hexdigest()==expected


def digest_file(path):
    with path.open('rb') as f:
        digest=hashlib.sha256()
        while block:=f.read(4<<20):
            digest.update(block)
        return digest.hexdigest()


def run():
    if receipt.exists() and out.exists():
        previous=json.loads(receipt.read_bytes())
        if previous['database']==job['database'] and previous['output']==digest_file(out):
            return previous
    req=urllib.request.Request(job['uri'],headers={'Authorization':job['auth']})
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        tmp=Path(tmp)
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req,timeout=180) as src:
            assert copy_verify(src,tmp/'a',job['archive'])
        with tarfile.open(tmp/'a') as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(('.sqlite','.db','.sqlite3')):
                    if copy_verify(tar.extractfile(m),tmp/'db',job['database']):
                        break
            else:
                raise ValueError(f'accepted database missing in archive {unit}')
        count=objects=0
        original=hashlib.sha256()
        with sqlite3.connect((tmp/'db').as_uri()+'?mode=ro&immutable=1',uri=True) as db, gzip.open(tmp/'projected','wb',compresslevel=2) as outstream:
            for i,b in db.execute('select ordinal,prediction from events order by ordinal'):
                assert i==count
                original.update(b+b'\n')
                frame=json.loads(b)
                for obj in frame['predictions']:
                    obj.pop('covariance', None)
                outstream.write(json.dumps(frame,separators=(',',':'),allow_nan=False).encode()+b'\n')
                count+=1
                objects+=len(frame['predictions'])
        assert count==job['events']
        result=dict(unit=unit,events=count,objects=objects,database=job['database'],archive=job['archive'],
                    prediction_sha256=original.hexdigest(),output=digest_file(tmp/'projected'))
        (tmp/'projected').replace(out)
        (tmp/'receipt').write_text(json.dumps(result))
        (tmp/'receipt').replace(receipt)
        return result


print(json.dumps(run()),flush=True)
