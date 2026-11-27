"""Once-only, read-only numerical acceptance of unit 80 on 216."""
from datetime import datetime
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback

PIN = 'cfcaa564cf147a1015cc41c6e42d8a03037cc37e69ad4a9c764a44ea1db4e950'
ORACLE = 'bf98a907bb6ce95a705da3a29ac996dd46ccea99428e5ca667e8d6abb249f51a'
OLD_ORACLE = '323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
REV = 'ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
MANIFEST = 'c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b'
NAME = 'rbf-v2v-unit80-fresh-cpu4'
ROOT = Path('/run/media/lbin/data/recover-before-fuse')
BASE = ROOT/'V2V-unit80-acceptance-20261127'
PREV = ROOT/'V2V-unit77'
FS = ROOT/'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
GIB = 1024**3
WORKERS = 4
STATES, EVENTS = 80567, 375


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def doc(path):
    return json.loads(path.read_bytes())


def save(path, values):
    with path.open('x') as out:
        json.dump(values, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())


def pin(path, expected):
    assert sha(path) == expected, path
    return path


def replace(text, original, modified):
    assert text.count(original) == 1, original
    return text.replace(original, modified, 1)


def capacity(db):
    with sqlite3.connect(db.as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
        rows, sizes, depths = [], [], []
        for c, in conn.execute('SELECT component FROM component_catalog ORDER BY component'):
            assert type(c) is int and c >= 0
            n, size = conn.execute(f'SELECT COUNT(*),COALESCE(SUM(LENGTH(raw)),0) FROM pc{c}_observations').fetchone()
            depth, = conn.execute(f'SELECT COALESCE(MAX(depth),0) FROM pc{c}_prefixes').fetchone()
            rows.append(n)
            sizes.append(size)
            depths.append(depth)
        event_bytes, = conn.execute('SELECT MAX(LENGTH(prediction)+LENGTH(audit)) FROM events').fetchone()
    return dict(top3_obs_bytes=sum(heapq.nlargest(3,sizes)),max_obs_rows=max(rows),
                max_depth=max(depths),max_event_bytes=event_bytes,database_bytes=db.stat().st_size)


def resources(out):
    reference = pin(PREV/'unit77-capacity-inventory-v1.json','b468be4802b9fc6076ae16015f92e2ce5b27436358e7b020873d8780ebf5bda8')
    control = pin(PREV/'unit0-compare-corrected-once/bounded.json','f4eefbbd3ebc4d01633a70b51c8239df70eb74eb2e3a6b46c5121ca022ec7ef9')
    base = doc(reference)['unit0']
    current = capacity(BASE/'original.sqlite')
    scale = max(1.0,*(current[k]/base[k] for k in current))
    required = max(12*GIB,4*GIB+math.ceil(2*doc(control)['cgroup_peak_bytes']*scale))
    cgroot = Path('/sys/fs/cgroup')
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE,FSROOT',str(cgroot)],text=True).split()==['cgroup2','/']
    group = Path('/proc/self/cgroup').read_text().strip()
    assert group.startswith('0::/') and '\n' not in group
    leaf = cgroot/group[4:]
    assert leaf.name==NAME+'.service'
    mem = int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:'))) * 1024
    cpus = len(os.sched_getaffinity(0))
    cur = leaf
    while cur != cgroot:
        try:
            limit, period = (cur/'cpu.max').read_text().split()
        except FileNotFoundError:
            assert 'cpu' not in (cur.parent/'cgroup.subtree_control').read_text().split()
            assert 'cpu' not in (cur/'cgroup.controllers').read_text().split()
        else:
            if limit != 'max':
                cpus = min(cpus,int(limit)/int(period))
        limit = (cur/'memory.max').read_text().strip()
        if limit != 'max':
            mem = min(mem,int(limit)-int((cur/'memory.current').read_text()))
        cur = cur.parent
    free = shutil.disk_usage(BASE).free
    save(out/'admission.json',dict(workers=WORKERS,cpu_slots=cpus,available_bytes=mem,estimated_required_bytes=required,
                                  data_free_bytes=free,estimate_is_empirical=True,inventory=current))
    assert cpus>=WORKERS and mem>=required and free>=48*GIB
    return leaf


def bounded_sources(work):
    src = BASE/'inputs'
    pin(src/'revised_oracle.py',ORACLE)
    pin(src/'runtime_readonly.py','ae6c868b916acdee0c64ce2a41bbc8323bad1214cff182c267790914f4c3492a')
    original_engine = pin(src/'parallel_fresh_state.py',
                          '887a844aa009be290b4aa044d8219370d042e3d449e03a5f5ab9610e5d23e34c').read_text()
    assert f'FROZEN_ORACLE_SHA256 = "{ORACLE}"' in original_engine
    engine = replace(original_engine,'    module = load_frozen_oracle(oracle_path, oracle_sha256)',
                     '    module = load_memory_bounded_oracle(oracle_path, oracle_sha256)')
    engine += '\nfrom bounded_kernel_oracle import load_memory_bounded_oracle\n'
    loader = pin(PREV/'bounded-kernel-candidate-check-once/bounded_kernel_oracle.py',
                 'cd37075af1c8de2da36136cfb394377015741a26bda6ddc7ade940b2ba975eb5').read_text()
    logger = pin(PREV/'unit77-step-entry-once/unit77_steps.py',
                 '309bcaa8a3810955fd556e35da8908a994c589fecb9541fdae90aa53df0b886a').read_text()
    logger = replace(logger,'STATES, EVENTS = 83753, 310',f'STATES, EVENTS = {STATES}, {EVENTS}')
    for name,body in (('parallel_fresh_state.py',engine),
                      ('bounded_kernel_oracle.py',replace(loader,OLD_ORACLE,ORACLE)),
                      ('unit77_steps.py',replace(logger,OLD_ORACLE,ORACLE))):
        compile(body,name,'exec')
        (work/name).write_text(body)
    for name in ('revised_oracle.py','runtime_readonly.py'):
        shutil.copyfile(src/name,work/name)
    shutil.copyfile(pin(PREV/'unit77-step-entry-once/sitecustomize.py',
                        'a66c951f9f9e1b67b7dbbbffa27aeb14b554d7a02bba9d0a728ecc549b0eed3b'),
                    work/'sitecustomize.py')
    shutil.copyfile(__file__,work/'unit80_fresh_216.py')
    return {p.name:sha(p) for p in work.iterdir()}


def sandbox(out, work):
    cmd=['bwrap','--unshare-all','--die-with-parent']
    mounts={'/sources':work,'/registered':BASE/'inputs','/production-db.sqlite':BASE/'original.sqlite'}
    for item in sorted(FS.iterdir()):
        if item.name in {'dev','proc','tmp','run','result'} or '/'+item.name in mounts:
            continue
        cmd += ['--symlink',os.readlink(item),'/'+item.name] if item.is_symlink() else ['--ro-bind',str(item),'/'+item.name]
    for target, real in mounts.items():
        cmd += ['--ro-bind',str(real),target]
    cmd += ['--dev','/dev','--tmpfs','/dev/shm','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run',
            '--bind',str(out),'/result','--remount-ro','/','--clearenv']
    variables=dict(PATH='/usr/bin:/bin',HOME='/tmp',PYTHONPATH='/sources',RBF_STEP_ATTEMPT=os.environ['INVOCATION_ID'],
                   RBF_STEP_ORACLE='/sources/revised_oracle.py',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for key,value in variables.items():
        cmd += ['--setenv',key,value]
    return cmd+['--chdir','/result','/usr/bin/python3.12','-Bu']


def numerical():
    from bounded_kernel_oracle import load_memory_bounded_oracle
    from parallel_fresh_state import verify_parallel
    from unit77_steps import summary

    oracle=Path('/sources/revised_oracle.py')
    module=load_memory_bounded_oracle(oracle,ORACLE)
    assert module.ATOL==module.RTOL==1e-8
    out=Path('/result')
    db=Path('/production-db.sqlite')
    plan=doc(Path('/registered/source-plan.json'))
    assert (plan['unit'],plan['revision'],plan['expected_states'],plan['events'])==(80,REV,STATES,EVENTS)
    save(out/'numeric-started.json',dict(unit=80,workers=WORKERS,started_at=datetime.now().astimezone().isoformat()))
    result,execution=verify_parallel(db,PIN,oracle,ORACLE,workers=WORKERS,progress=lambda row:print(json.dumps(row),flush=True))
    assert result['sequence']=='testoutput_CAV_data_2022-03-21-09-35-07_7'
    assert result['states']==STATES and result['events']==EVENTS and result['atol']==result['rtol']==1e-8
    assert execution['workers_used']==WORKERS and execution['rank_coverage_complete'] is True
    binding=dict(unit=80,kind='fresh_state',database=str(db),database_sha256=PIN,reference_sha256=REV,
                 manifest_sha256=MANIFEST,entry_sha256=sha(Path(__file__)),
                 revised_oracle_sha256=ORACLE,prior_ci_review_sha256=plan['registered']['roundoff-review.json']['sha256'],
                 readback_sha256=plan['registered']['archive-readback.json']['sha256'],automatic_retry=False)
    report=dict(binding=binding,result=result,parallel_execution=execution)
    durable=summary(out/'steps',report)
    assert durable['attempt']==os.environ['RBF_STEP_ATTEMPT']
    durable['log_sha256']={p.name:sha(p) for p in sorted((out/'steps').glob('rank-*.jsonl'))}
    save(out/'step-readback.json',durable)
    save(out/'fresh-state.json',report)


def main():
    assert __debug__ and sys.platform=='linux'
    if sys.argv[1:]==['numeric']:
        assert sys.version_info[:2]==(3,12)
        numerical()
        return
    assert not sys.argv[1:]
    out=BASE/'fresh-cpu4-once'
    out.mkdir()
    outcome=dict(unit=80,status='failed',automatic_retry=False,start_unix=time.time())
    try:
        assert subprocess.check_output(['findmnt','-n','-o','TARGET','-T',str(BASE)],text=True).strip()=='/run/media/lbin/data'
        source=doc(BASE/'source-verified.json')
        assert source['unit']==80 and source['ready_for_fresh_state_preflight']
        pin(BASE/'original.sqlite',PIN)
        leaf=resources(out)
        work=out/'runtime'
        work.mkdir()
        save(out/'runtime-sources.json',bounded_sources(work))
        cmd=sandbox(out,work)
        with (out/'console.log').open('x') as log:
            subprocess.run(cmd+['/sources/unit77_steps.py','--self-test'],stdout=log,stderr=subprocess.STDOUT,check=True)
            (out/'steps').mkdir()
            subprocess.run(cmd+['/sources/unit80_fresh_216.py','numeric'],stdout=log,stderr=subprocess.STDOUT,check=True)
        outcome.update(status='passed',database_sha256=PIN,workers=WORKERS,memory_peak=int((leaf/'memory.peak').read_text()),
                       result_sha256=sha(out/'fresh-state.json'),step_readback_sha256=sha(out/'step-readback.json'))
    except BaseException:
        outcome['error']=traceback.format_exc()
        raise
    finally:
        outcome['end_unix']=time.time()
        save(out/'terminal.json',outcome)


if __name__=='__main__':
    main()
