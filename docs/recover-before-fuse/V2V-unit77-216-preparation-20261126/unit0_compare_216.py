"""One source preflight per variant, then two sequential unit 0 measurements on 216."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/run/media/lbin/data/recover-before-fuse/V2V-unit77')
FS = ROOT.parent / 'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
TREES = ROOT / 'unit0-compare-preflight-once'
OUT = ROOT / 'unit0-compare-corrected-once'
AUTH = Path('/Volumes/Data/test/recover-before-fuse')
ENTRY = Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101/parallel_qualified_linux_entry.py')
DB = Path('V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/nominal-path-fix/collected-20261026T102258/complete-unit-0000/replay/sequence-0.sqlite')
PIN = '439eb4dc5e38dded28512bc986d9633e9c58274af625a6889315d0e0f4b27dc4'
ROUTES = {'baseline':'84493840c272f2a1a6e88da6869447433ff1866e2934192e8b2e2c8e2f26903b',
          'bounded':'186cdd38e9fbe9b956a0300c913c0ff6cbe1a540dd5e6b19453c63fd49e1b807'}
GIB = 1024**3


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def resources(phase):
    path = Path('/sys/fs/cgroup')
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE,FSROOT','/sys/fs/cgroup'],text=True).split() == ['cgroup2','/']
    cg = Path('/proc/self/cgroup').read_text().strip()
    assert cg.startswith('0::/') and '\n' not in cg
    leaf = path / cg[4:]
    assert leaf.name == 'rbf-v2v77-unit0-' + phase + '.service'
    slots = float(len(os.sched_getaffinity(0)))
    mem = int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))) * 1024
    current = leaf
    while current != path:
        quota, period = (current/'cpu.max').read_text().split()
        if quota != 'max':
            slots = min(slots, int(quota)/int(period))
        limit = (current/'memory.max').read_text().strip()
        if limit != 'max':
            mem = min(mem, int(limit)-int((current/'memory.current').read_text()))
        current = current.parent
    free = shutil.disk_usage(ROOT).free
    assert slots >= 8 and mem >= 12*GIB and free >= 8*GIB, (slots,mem,free)
    assert int((leaf/'memory.peak').read_text()) > 0
    return leaf, dict(cpu_slots=slots,available_bytes=mem,free_disk_bytes=free,cgroup=str(leaf))


def run(variant, phase):
    dest = OUT / (phase+'-'+variant)
    dest.mkdir()
    tree = TREES / variant
    assert sha(tree/'route.json') == ROUTES[variant]
    assert sha(tree/ENTRY) == '367d1cfc34cd56871a5decb385dfc13681e4c36be18756dc8654b0c5fabc20e5'
    db = ROOT/'unit0-historical-source-once/sequence-0.sqlite'
    assert sha(db) == PIN
    cmd = ['bwrap','--unshare-all','--die-with-parent']
    for item in sorted(FS.iterdir()):
        if item.name in ('dev','proc','tmp','run','Volumes','result'):
            continue
        cmd += ['--symlink',os.readlink(item),'/'+item.name] if item.is_symlink() else ['--ro-bind',str(item),'/'+item.name]
    cmd += ['--dir',str(AUTH),'--ro-bind',str(tree),str(AUTH),'--ro-bind',str(db),str(AUTH/DB),
            '--dev','/dev','--tmpfs','/dev/shm','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run',
            '--bind',str(dest),'/result','--remount-ro','/','--clearenv']
    for name,value in dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',V2V_FRESH_STATE_PROCESSES='4').items():
        cmd += ['--setenv',name,value]
    cmd += ['--chdir',str(AUTH/ENTRY.parent),'/usr/bin/python3.12','-Bu',str(AUTH/ENTRY),
            '--route',str(AUTH/'route.json'),'--route-sha256',ROUTES[variant]]
    if phase=='preflight':
        cmd += ['--preflight-only']
    else:
        cmd += ['--database',str(AUTH/DB),'--database-sha256',PIN,'--output','/result/science']
    start = time.monotonic()
    with (dest/'console.log').open('x') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    elapsed = time.monotonic()-start
    if phase=='preflight':
        reply = json.loads((dest/'console.log').read_text())
        assert reply['complete_original_control_and_source_gate_passed'] is True and reply['numeric_attempt_consumed'] is False
        return
    assert json.loads((dest/'science/terminal.json').read_bytes())['failure'] is None
    report = json.loads((dest/'science/result.json').read_bytes())
    reference = ROOT/'source-stage-once/cpu4-qualification.json'
    assert sha(reference)=='559df318a1feb747c86483e3d1bff970ce11c4ce40e0004e188b3bf5d71dbb98'
    expected = json.loads(reference.read_bytes())['historical_reference_result']
    result = report['result']
    assert result.keys()==expected.keys() and all(result[k]==v for k,v in expected.items() if k!='max_abs_error')
    ex = report['parallel_execution']
    assert ex['workers_used']==ex['workers']==4 and len(set(ex['process_ids']))==4
    assert ex['rank_coverage_complete'] and ex['per_process_blas_threads_verified']
    assert sorted(s['rank'] for s in ex['shards'])==[0,1,2,3]
    if variant=='bounded':
        for shard in ex['shards']:
            stats=shard['component_cache_counters']
            assert stats and all(s['max_retained']<=2 for s in stats)
    return dict(end_to_end_seconds=elapsed,result=result,worker_cpu_seconds=ex['CPU_seconds'],
                by_rank={s['rank']:s['result'] for s in ex['shards']},result_sha256=sha(dest/'science/result.json'))


def main():
    assert __debug__ and sys.platform=='linux'
    phase, = sys.argv[1:]
    assert phase in ('preflight',*ROUTES)
    if phase=='preflight':
        OUT.mkdir()
    rc = {'phase':phase,'started_unix':time.time(),'status':'failed'}
    try:
        if phase!='preflight':
            previous='baseline' if phase=='bounded' else 'preflight'
            assert json.loads((OUT/(previous+'.json')).read_bytes())['status']=='passed'
        leaf,rc['resources']=resources(phase)
        if phase=='preflight':
            for variant in ROUTES:
                run(variant,phase)
        else:
            rc['measurement']=run(phase,'numeric')
            if phase=='bounded':
                first=json.loads((OUT/'baseline.json').read_bytes())['measurement']
                current=json.loads(json.dumps(rc['measurement']))
                assert first['result']==current['result'] and first['by_rank']==current['by_rank']
        rc['cgroup_peak_bytes']=int((leaf/'memory.peak').read_text())
        rc['status']='passed'
    except BaseException:
        rc['error']=traceback.format_exc()
        raise
    finally:
        rc['finished_unix']=time.time()
        write(OUT/(phase+'.json'),rc)


if __name__=='__main__':
    main()
