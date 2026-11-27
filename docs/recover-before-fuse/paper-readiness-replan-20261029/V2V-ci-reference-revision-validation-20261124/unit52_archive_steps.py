"""Check distinct contiguous sections of both serialized event streams in eight processes."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import multiprocessing
import os
from pathlib import Path
import sqlite3


def compare_section(directory, dbfile, first, last, offsets, rank, barrier):
    barrier.wait(90)
    with closing(sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        for filename,column in [('audit.jsonl','audit'),('predictions.jsonl','prediction')]:
            with (directory/filename).open('rb') as f:
                f.seek(offsets[filename][rank])
                count=0
                for ordinal,blob in db.execute('select ordinal,'+column+' from events where ordinal>=? and ordinal<? order by ordinal',(first,last)):
                    assert ordinal==first+count and f.readline()==blob+b'\n'
                    count+=1
                assert count==last-first and f.tell()==offsets[filename][rank+1]
    print('UNIT52_ARCHIVE_STEP',rank,first,last,last-first,flush=True)
    return os.getpid(),last-first


def compare_streams(directory,dbfile,events):
    assert events>=8
    cuts=[events*i//8 for i in range(9)]
    offsets={}
    for filename in ('audit.jsonl','predictions.jsonl'):
        with (directory/filename).open('rb') as f:
            positions=[0]
            for i in range(events):
                assert f.readline().endswith(b'\n')
                if i+1 in cuts:positions.append(f.tell())
            assert f.read(1)==b'' and len(positions)==9
            offsets[filename]=positions
    ctx=multiprocessing.get_context('spawn')
    with ctx.Manager() as manager,ProcessPoolExecutor(8,mp_context=ctx) as pool:
        barrier=manager.Barrier(8)
        jobs=[pool.submit(compare_section,directory,dbfile,cuts[i],cuts[i+1],offsets,i,barrier) for i in range(8)]
        rows=[j.result() for j in jobs]
    assert len({pid for pid,_ in rows})==8 and sum(count for _,count in rows)==events
