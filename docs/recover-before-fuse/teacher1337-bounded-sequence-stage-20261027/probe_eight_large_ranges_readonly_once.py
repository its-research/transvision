"""One bounded128MiB read-only range probe; original download is untouched."""
from pathlib import Path
import concurrent.futures
import datetime
import hashlib
import json
import os
import time
import urllib.parse
import requests
from clearml import Task
from clearml.backend_api.session import Session

P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
SOURCE=B/'teacher1337-original-rank-transport-20261027/rank6/replay-rank6.tar.gz.partial'
OUT=P/'rank6-eight-large-range-readonly-probe-once'

def main():
    OUT.mkdir(exist_ok=False)
    meta=json.loads((P/'rank6-registered-source-live.json').read_bytes())
    assert meta['bytes']==34284235654 and meta['sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
    assert urllib.parse.urlsplit(meta['url']).netloc=='10.100.34.118:8081'
    task=Task.get_task(task_id=meta['task_id']);task.reload();asset=task.artifacts['replay-rank6']
    assert asset.size==meta['bytes'] and asset.hash==meta['sha256'] and asset.url==meta['url']
    assert not any(p.is_symlink() for p in (SOURCE,*SOURCE.parents))
    size=16*1024**2
    ranges=[(1024**3+i*size,size) for i in range(8)]
    stat=SOURCE.stat();assert stat.st_size>max(o+n for o,n in ranges)
    s=Session();headers=s.add_auth_headers({'Accept-Encoding':'identity'})
    start=time.monotonic();deadline=start+240
    result=[]

    def probe(offset,length):
        # Read existing immutable prefix bytes through an independent file
        # descriptor. Do not touch the active writer's offset or any output.
        h=hashlib.sha256()
        with SOURCE.open('rb') as f:
            f.seek(offset);remaining=length
            while remaining:
                b=f.read(min(1024**2,remaining));assert b;h.update(b);remaining-=len(b)
        expected=h.hexdigest();received=0;digest=hashlib.sha256();begin=time.monotonic()
        local_headers=dict(headers,Range=f'bytes={offset}-{offset+length-1}')
        try:
            with requests.get(meta['url'],headers=local_headers,stream=True,allow_redirects=False,timeout=(20,30)) as r:
                assert r.status_code==206
                assert r.headers.get('Content-Range')==f'bytes {offset}-{offset+length-1}/{meta["bytes"]}'
                assert r.headers.get('Content-Encoding','identity') in ('','identity')
                r.raw.decode_content=False
                while True:
                    if time.monotonic()>deadline:raise TimeoutError('bounded240second total probe deadline')
                    b=r.raw.read(1024**2)
                    if not b:break
                    received+=len(b);assert received<=length;digest.update(b)
            assert received==length and digest.hexdigest()==expected
            return dict(offset=offset,requested=length,received=received,wall_seconds=time.monotonic()-begin,
                        status='passed',range_SHA=expected,existing_prefix_bytes_exact=True)
        except BaseException as e:
            return dict(offset=offset,requested=length,received=received,wall_seconds=time.monotonic()-begin,
                        status='failed_preserved',error=type(e).__name__,message=str(e),automatic_retry=False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending={pool.submit(probe,*r) for r in ranges}
        while pending:
            done,pending=concurrent.futures.wait(pending,timeout=20,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                row=f.result();result.append(row);print(json.dumps({'range_completed':row}),flush=True)
            if not done:print(json.dumps({'phase':'bounded_range_reads_pending','pending':len(pending),'wall_seconds':time.monotonic()-start}),flush=True)
    elapsed=time.monotonic()-start;after=SOURCE.stat()
    assert after.st_ino==stat.st_ino and after.st_dev==stat.st_dev and after.st_size>=stat.st_size
    passed=all(r['status']=='passed' for r in result)
    report={'at':datetime.datetime.now().astimezone().isoformat(),'registered_task':meta['task_id'],
            'registered_archive_SHA':meta['sha256'],'requested_bytes':8*size,'received_bytes':sum(r['received'] for r in result),
            'concurrent_requests':8,'probe_wall_seconds':elapsed,'ranges':sorted(result,key=lambda r:r['offset']),
            'all_ranges_full_SHA_equal_existing_prefix':passed,
            'probe_bytes_per_second':sum(r['received'] for r in result)/elapsed,
            'original_partial_bytes_before':stat.st_size,'original_partial_bytes_after':after.st_size,
            'original_download_growth_during_probe':after.st_size-stat.st_size,
            'original_download_growth_bytes_per_second_during_probe':(after.st_size-stat.st_size)/elapsed,
            'original_file_inode_preserved':True,'original_download_stopped_restarted_or_written_by_probe':False,
            'new_full_archive_download_started':False,'full_archive_SHA_qualified_by_probe':False,
            'numeric_execution':False,'automatic_retry':False,
            'scope':'Bounded range consistency and transport throughput only. Existing prefix is not complete whole-archive acceptance. Concurrent original transfer shares the server/network; this is not an isolated benchmark.'}
    with (OUT/'result.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('ranges','scope')}),flush=True)

if __name__=='__main__':main()
