"""Lossless score compression and release of verified task-owned transport copies."""
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import os
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


@contextmanager
def open_scores_writer(path):
    # Write compressed bytes directly; never materialize an uncompressed copy.
    with Path(path).open('xb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as zipped:
            with io.TextIOWrapper(zipped,encoding='utf-8',newline='\n') as text:
                yield text


def score_metadata(path):
    path=Path(path);h=hashlib.sha256();count=0
    with gzip.open(path,'rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block);count+=len(block)
    return dict(path=path.name,sha256=digest(path),format='gzip-jsonl-v1',
                uncompressed_sha256=h.hexdigest(),uncompressed_bytes=count)


class _HashingTextReader:
    def __init__(self,raw):self.raw=raw;self.h=hashlib.sha256();self.count=0
    def _decode(self,block):
        self.h.update(block);self.count+=len(block);return block.decode('utf-8')
    def __iter__(self):return self
    def __next__(self):
        block=self.raw.readline()
        if not block:raise StopIteration
        return self._decode(block)
    def read(self):return self._decode(self.raw.read())


@contextmanager
def open_verified_scores(path,record):
    path=Path(path)
    assert record['format']=='gzip-jsonl-v1' and path.name==record['path']
    assert type(record['uncompressed_bytes']) is int and record['uncompressed_bytes']>=0
    assert digest(path)==record['sha256']
    with gzip.open(path,'rb') as raw:
        reader=_HashingTextReader(raw)
        yield reader
        assert raw.read(1)==b'', 'score stream was not completely consumed'
        assert reader.count==record['uncompressed_bytes'] and reader.h.hexdigest()==record['uncompressed_sha256']
    assert digest(path)==record['sha256']


def release_transport_archives(base,specs):
    """Only callers with restored/verified inputs may release these four copies.

    Registered originals are unchanged. Every owned candidate is hashed before
    any unlink. A durable ledger preserves both intent and completed releases.
    """
    base=Path(base).absolute()
    allowed={'cache.tar.gz','payload.tar.gz','training-archive.tar.gz','runtime-dependencies.tar.gz'}
    assert set(specs)==allowed
    assert not any(p.is_symlink() for p in (base,*base.parents))
    ledger=base/'transport-release.json';assert not ledger.exists()
    checked=[]
    for name,spec in sorted(specs.items()):
        path=base/name;assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size==spec['bytes'] and digest(path)==spec['sha256']
        checked.append(dict(name=name,bytes=spec['bytes'],sha256=spec['sha256']))
    state=dict(original_registered_artifacts_unchanged=True,verified_candidates=checked,released=[],released_bytes=0)
    def save():
        partial=ledger.with_name(ledger.name+'.partial')
        with partial.open('x') as out:json.dump(state,out,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())
        os.replace(partial,ledger)
    save()
    for row in checked:
        path=base/row['name']
        assert not path.is_symlink() and path.stat().st_size==row['bytes'] and digest(path)==row['sha256']
        path.unlink();state['released'].append(row['name']);state['released_bytes']+=row['bytes'];save()
    return state
