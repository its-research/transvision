"""Run the qualified two-component engine on the registered unit 77 source once."""
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/run/media/lbin/data/recover-before-fuse/V2V-unit77')
OUT = ROOT / 'unit77-bounded-production-once'
STAGED = ROOT / 'source-stage-once'
CONTROL = ROOT / 'unit0-compare-corrected-once'
DB = ROOT / 'input-inspection-once/original.sqlite'
DB_SHA = '46522a16769a2f55ecbccfc20dbc2aaea97e7c1ac4064c8b28b948fb9c15489d'
ROUTE_SHA = '186cdd38e9fbe9b956a0300c913c0ff6cbe1a540dd5e6b19453c63fd49e1b807'
ENGINE = '2ce22dc8892ee9179814caf37ab797f081e0293e0cc4cef719e7af673035eb30'
BASE_KIND = 'V2V_fresh_state_multicore_execution_candidate_v1'
KIND = 'V2V_fresh_state_bounded_component_candidate_v1'
GIB = 1024**3


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Source mismatch: {path}')
    return path


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    with (OUT/name).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def module(name, path, pin):
    spec = importlib.util.spec_from_file_location(name, checked(path, pin))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def make_validator(original):
    # Specialize only the two identity comparisons. The original proof continues
    # to be checked by the unmodified historical validator.
    source = inspect.getsource(original.validate_execution)
    marker = '"' + BASE_KIND + '"'
    assert source.count(marker) == 1 and source.count('SOURCES["parallel_fresh_state.py"]') == 1
    scope = dict(vars(original), SOURCES={**original.SOURCES, 'parallel_fresh_state.py': ENGINE})
    exec(compile(source.replace(marker, repr(KIND)), '<bounded-execution-identity>', 'exec'), scope)
    return scope['validate_execution']


def qualify(original, tree, rel):
    inspector = digest(tree/rel.parent/'runtime_readonly.py')
    old = read(checked(STAGED/'cpu4-qualification.json','559df318a1feb747c86483e3d1bff970ce11c4ce40e0004e188b3bf5d71dbb98'))
    sig = original.validate_control(old, inspector)
    baseline = read(checked(CONTROL/'numeric-baseline/science/result.json','7c766bdb597250fe9bdd8b5d4e06fef0d3ce3f92b83f1773076f8a35f0bf07e4'))
    bounded = read(checked(CONTROL/'numeric-bounded/science/result.json','de2823b48e87c11cfa65a185992b029b72fcf6e26ba49519ce640f81e560ecd5'))
    before = read(checked(CONTROL/'baseline.json','f3617642c21fe0857f32d159e1a25d5ef36806b423767f67d6007b63c34d1f7c'))
    after = read(checked(CONTROL/'bounded.json','f4eefbbd3ebc4d01633a70b51c8239df70eb74eb2e3a6b46c5121ca022ec7ef9'))
    assert before['status']==after['status']=='passed'
    assert baseline['result']==bounded['result']==after['measurement']['result']
    assert before['measurement']['by_rank']==after['measurement']['by_rank']
    original.validate_result(bounded['result'], old['historical_reference_result'])
    original.validate_execution(baseline['parallel_execution'], baseline['result'], inspector, sig)
    verify = make_validator(original)
    def verify_report(report):
        ex = report['parallel_execution']
        assert report['binding']['runtime_route_sha256']==ROUTE_SHA
        verify(ex, report['result'], inspector, sig)
        for shard in ex['shards']:
            stats = shard['component_cache_counters']
            assert len(stats)==1 and stats[0]['limit']==2 and 0 < stats[0]['max_retained'] <= 2
    verify_report(bounded)
    for field, value in [('source_sha256',original.SOURCES['parallel_fresh_state.py']),('kind',BASE_KIND),('rank_coverage_complete',False)]:
        forged = copy.deepcopy(bounded)
        forged['parallel_execution'][field]=value
        try:
            verify_report(forged)
        except (AssertionError, ValueError):
            continue
        raise ValueError('Tampered receipt accepted: '+field)
    return verify_report, after['cgroup_peak_bytes']


def resources(peak):
    inventory = read(checked(ROOT/'unit77-capacity-inventory-v1.json','b468be4802b9fc6076ae16015f92e2ce5b27436358e7b020873d8780ebf5bda8'))
    metrics = ('top3_obs_bytes','max_obs_rows','max_depth','max_event_bytes','database_bytes')
    scale = max(1.0, *(inventory['unit77'][k]/inventory['unit0'][k] for k in metrics))
    # Empirical launch estimate, not a worst-case upper bound or a process limit.
    required = max(12*GIB, 4*GIB+math.ceil(2*peak*scale))
    cgroot = Path('/sys/fs/cgroup')
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE,FSROOT',str(cgroot)],text=True).split()==['cgroup2','/']
    cg = Path('/proc/self/cgroup').read_text().strip()
    assert cg.startswith('0::/') and '\n' not in cg
    leaf = cgroot/cg[4:]
    assert leaf.name=='rbf-v2v-unit77-bounded-formal.service'
    cpu = float(len(os.sched_getaffinity(0)))
    mem = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    cur = leaf
    while cur!=cgroot:
        quota, period = (cur/'cpu.max').read_text().split()
        if quota!='max': cpu=min(cpu,int(quota)/int(period))
        limit=(cur/'memory.max').read_text().strip()
        if limit!='max': mem=min(mem,int(limit)-int((cur/'memory.current').read_text()))
        cur=cur.parent
    free=shutil.disk_usage(ROOT).free
    admission=dict(cpu_slots=cpu, available_memory_bytes=mem, required_memory_bytes=required,
                   empirical_workload_ratio=scale, control_cgroup_peak_bytes=peak,
                   free_disk_bytes=free, inventory=inventory, original_cpu4_gate_bytes=36*GIB)
    save('resource-admission.json',admission)
    assert cpu>=4 and mem>=required and free>=48*GIB+DB.stat().st_size+516760869
    return leaf


def execute():
    harness = module('control_layout', ROOT/'unit0-compare-entry-once/unit0_compare_216.py','47016de2f397dfb74052c22aaa50c318708578437af520798989d16e221145ce')
    old = module('historical_production',STAGED/'production_entry.py','1b1caec8b961eeed7c2ba837060ee5d8f6828a9a19717b3cdcd8388cd3c27b5d')
    tree = harness.TREES/'bounded'
    route = read(checked(tree/'route.json',ROUTE_SHA))
    for name,pin in route['adapter_sources'].items():
        assert Path(name).name==name
        checked(tree/harness.ENTRY.parent/name,pin)
    verify, peak = qualify(old,tree,harness.ENTRY)
    leaf=resources(peak)
    src = read(checked(STAGED/'unit77.json','00cdfac529f20960391cb3b99d791f91c3ecef14d161c6dc2996d640fe0e7b1e'))
    assert src['case']['unit']==77 and src['case']['events']==310 and src['case']['expected_original_factor_rows']==39391
    assert src['database']['sha256']==DB_SHA and src['database']['bytes']==DB.stat().st_size
    checked(DB,DB_SHA)
    checked(ROOT/'inputs/unit77-complete-resume.tar.gz',src['archive']['sha256'])
    historical=checked(ROOT/'unit0-historical-source-once/sequence-0.sqlite',harness.PIN)
    cmd=['bwrap','--unshare-all','--die-with-parent']
    for item in sorted(harness.FS.iterdir()):
        if item.name in ('dev','proc','tmp','run','Volumes','result','production-db.sqlite'): continue
        cmd += ['--symlink',os.readlink(item),'/'+item.name] if item.is_symlink() else ['--ro-bind',str(item),'/'+item.name]
    cmd += ['--dir',str(harness.AUTH),'--ro-bind',str(tree),str(harness.AUTH),'--ro-bind',str(historical),str(harness.AUTH/harness.DB),
            '--ro-bind',str(DB),'/production-db.sqlite','--dev','/dev','--tmpfs','/dev/shm','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run',
            '--bind',str(OUT),'/result','--remount-ro','/','--clearenv']
    for k,v in dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',V2V_FRESH_STATE_PROCESSES='4',CUDA_VISIBLE_DEVICES='').items():
        cmd+=['--setenv',k,v]
    cmd+=['--chdir',str(harness.AUTH/harness.ENTRY.parent),'/usr/bin/python3.12','-Bu',str(harness.AUTH/harness.ENTRY),
          '--route',str(harness.AUTH/'route.json'),'--route-sha256',ROUTE_SHA]
    pre=subprocess.check_output(cmd+['--preflight-only'],text=True)
    gate=json.loads(pre)
    assert gate['complete_original_control_and_source_gate_passed'] and gate['numeric_attempt_consumed'] is False
    save('source-gate.json',dict(frozen_preflight=gate,unit=77,input_sha256=DB_SHA,archive=src['archive'],
         route_sha256=ROUTE_SHA,engine_sha256=ENGINE,entry_sha256=digest(Path(__file__)),negative_controls_passed=3,
         comparison_sha256=digest(CONTROL/'bounded.json'),invocation_id=os.environ['INVOCATION_ID']))
    with (OUT/'console.log').open('x') as log:
        start=time.time()
        subprocess.run(cmd+['--database','/production-db.sqlite','--database-sha256',DB_SHA,'--output','/result/science'],stdout=log,stderr=subprocess.STDOUT,check=True)
    report=read(OUT/'science/result.json')
    verify(report)
    result=report['result']
    assert report['binding']==read(OUT/'science/binding.json') and report['binding']['database_sha256']==DB_SHA
    assert read(OUT/'science/terminal.json')['failure'] is None
    assert result['database_sha256']==DB_SHA and result['events']==310 and result['states']==83753 and result['sequence']==src['case']['sequence_id']
    checked(DB,DB_SHA)
    return dict(scope='unit77_fresh_state',result=result,source_gate_sha256=digest(OUT/'source-gate.json'),
                report_sha256=digest(OUT/'science/result.json'),cgroup_peak_bytes=int((leaf/'memory.peak').read_text()),
                started_unix=start,six_check_join_pending=True)


if __name__=='__main__':
    assert sys.platform=='linux' and __debug__ and not sys.flags.optimize
    OUT.mkdir()
    receipt=dict(unit=77,status='failed',automatic_retry=False,attempt_started_unix=time.time())
    try:
        receipt.update(execute())
        receipt['status']='passed'
    except BaseException:
        receipt['error']=traceback.format_exc()
        raise
    finally:
        receipt['finished_unix']=time.time()
        save('terminal.json',receipt)
