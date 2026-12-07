"""One real rank, exact sources and inputs, durable receipt before own scratch release.

Caller must pin live producer identity and provide an authenticated registered URL.
No retry or next-rank scheduling; no full forest state/metric acceptance claim.
"""
import hashlib,json,os,resource,sys,time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('artifact redirect forbidden')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

OBSERVER = None

REQUIRED_SOURCES = frozenset((
    'execution-contract.json', 'qualification-contract.json', 'dispatch-binding.json',
    'forest_rank_inputs_candidate.py', 'bounded_rank_transport_progress_candidate.py',
    'rank_durable_eta_observer_candidate.py', 'storage_stage_eta_candidate.py',
    'durable_eta_log_candidate.py', 'stream_archive.py', 'verify_original_forest_rank_progress_candidate.py'))

def verify_sources(root, pins):
    if not isinstance(pins, dict) or not REQUIRED_SOURCES.issubset(pins):
        raise ValueError('required source pins missing')
    for name, pin in pins.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or str(relative) != name:
            raise ValueError('invalid source path')
        if not isinstance(pin, str) or len(pin) != 64 or any(c not in '0123456789abcdef' for c in pin):
            raise ValueError('invalid source digest')
        if sha(root / relative) != pin:
            raise ValueError('source digest mismatch')

def consume_http_response(response, *, root, out, spec, contract, source_pins, rank, observer=None, **inputs):
    from bounded_rank_transport_progress_candidate import consume_rank
    if response.status != 200:
        raise ValueError('artifact HTTP status rejected')
    lengths = response.headers.get_all('Content-Length', [])
    if len(lengths) != 1 or not lengths[0].isdigit() or int(lengths[0]) != spec['artifact']['bytes']:
        raise ValueError('artifact length rejected')
    if response.headers.get_all('Transfer-Encoding', []):
        raise ValueError('artifact transfer encoding rejected')
    encodings = response.headers.get_all('Content-Encoding', [])
    if encodings not in ([], ['identity']):
        raise ValueError('artifact content encoding rejected')
    return consume_rank(response, out/('rank'+str(rank)+'-scratch'),
        archive_bytes=spec['artifact']['bytes'],archive_sha256=spec['artifact']['sha256'],
        max_unpacked_bytes=spec['max_unpacked_bytes'],max_members=spec['max_members'],
        free_reserve_bytes=contract['resources']['free_reserve_bytes'],
        extractor_path=root/'stream_archive.py',extractor_sha256=source_pins['stream_archive.py'],
        verifier_path=root/'verify_original_forest_rank_progress_candidate.py',
        verifier_sha256=contract['source_pins']['verify_original_forest_rank_progress_candidate.py'],
        report_path=out/('rank'+str(rank)+'-verification.json'),rank=rank,observer=observer,**inputs)

def run():
    global OBSERVER
    root=Path('/job');out=Path('/output')
    raw=sys.stdin.buffer.readline(1048577)
    assert len(raw)<=1048576 and raw.endswith(b'\n')
    request=json.loads(raw)
    verify_sources(root, request['source_pins'])
    contract=json.loads((root/'execution-contract.json').read_bytes())
    from rank_durable_eta_observer_candidate import RankETAObserver
    OBSERVER=RankETAObserver(out/'eta.jsonl',attempt_id=contract['eta_extension']['attempt_id'],max_bytes=contract['eta_extension']['max_log_bytes'])
    resources=json.loads((root/'qualification-contract.json').read_bytes())['resource_contract']
    assert os.sched_getaffinity(0)==set(resources['CPU_affinity'])
    assert resources['RAM_bytes']==2147483648 and resources['swap_bytes']==0
    cg=Path('/sys/fs/cgroup')
    assert int((cg/'memory.max').read_text())==resources['RAM_bytes']
    assert int((cg/'memory.swap.max').read_text())==0
    quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
    resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
    rank=request['rank'];assert type(rank) is int and 0<=rank<8
    spec=contract['ranks'][rank];assert spec['rank']==rank
    parsed=urlsplit(request['url'])
    assert parsed.scheme=='http' and parsed.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
    assert not parsed.username and not parsed.password and not parsed.fragment
    sys.path.insert(0,str(root))
    from forest_rank_inputs_candidate import load_rank_inputs
    from bounded_rank_transport_progress_candidate import consume_rank
    job=json.loads((root/'dispatch-binding.json').read_bytes())['jobs'][0];plan=job['plan']
    assert job['task_id']==contract['task_id'] and job['recipe_sha256']==contract['recipe_sha256']
    assert hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==contract['recipe_sha256']
    base=Path('/Volumes/Data/test/recover-before-fuse')
    checkpoint,expected,events,groups,proof=load_rank_inputs(plan,
        base/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json',
        base/'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json',rank=rank,world=8)
    assert proof['selected_sequences']==spec['expected_sequences']
    assert proof['retained_reference_rows']==spec['expected_reference_rows']
    assert sum(len(groups[s]) for s in proof['selected_sequences'])==spec['expected_events']
    print(json.dumps({'stage':'rank_archive_stream_begin','rank':rank,'time':time.time(),'ETA_seconds':None,'ETA_reason':'full SQLite and archive costs not measured'}),flush=True)
    req=Request(request['url'],headers={'Authorization':'Bearer '+request['token'],'Accept-Encoding':'identity'})
    with build_opener(NoRedirect()).open(req,timeout=60) as response:
        released=consume_http_response(response, root=root, out=out, spec=spec,
            contract=contract, source_pins=request['source_pins'], rank=rank, observer=OBSERVER, world=8,
            plan=plan,checkpoint=checkpoint,expected=expected,events=events,groups=groups,method='rbf')
    return dict(status='completed',rank=rank,scientific_acceptance=False,full_forest_accepted=False,release_receipt_sha256=sha(released),input_proof=proof,
                  memory_peak_bytes=int((cg/'memory.peak').read_text()),
                  memory_observation={name:(cg/name).read_text() for name in ('memory.max','memory.current','memory.events','memory.stat','memory.swap.max','memory.swap.current')})

def main(output_root=Path('/output')):
    # Exclusive lifetime marker prevents re-entry before any work or input reads.
    with (output_root / 'entry-attempt.json').open('x') as marker:
        json.dump({'started_at': time.time(), 'retry_allowed': False}, marker)
        marker.flush()
        os.fsync(marker.fileno())
    if (output_root / 'terminal.json').exists():
        raise FileExistsError('existing terminal preserved')
    result = {'status': 'failed', 'scientific_acceptance': False, 'full_forest_accepted': False}
    failed = False
    try:
        result = run()
        if OBSERVER is not None: OBSERVER.close()
    except BaseException as exc:
        failed = True
        result['error_type'] = type(exc).__name__
        if OBSERVER is not None and not OBSERVER.closed:
            try: OBSERVER.close(failed=True)
            except BaseException as log_error: result['eta_close_error_type']=type(log_error).__name__
    finally:
        with (output_root / 'terminal.json').open('x') as f:
            json.dump(result, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        fd = os.open(output_root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    # Outside the exception handler: no chained traceback can expose request secrets.
    if failed:
        raise RuntimeError('rank verification failed; preserve scratch; no automatic retry')

if __name__ == '__main__':
    main()
