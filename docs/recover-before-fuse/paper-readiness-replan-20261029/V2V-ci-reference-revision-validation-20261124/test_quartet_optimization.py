import importlib.util
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from quartet_profiles import kernel_source
from quartet_resources import GIB, plan, resources


def install(module):
    namespace = {}
    exec(compile(kernel_source(), 'quartet_prefix_kernel.py', 'exec'), namespace)
    namespace['install'](module)


def oracle():
    path=Path(__file__).with_name('unit80-216-followup')/'revised_oracle.py'
    spec=importlib.util.spec_from_file_location('frozen_control',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_db():
    db=sqlite3.connect(':memory:')
    db.executescript('''
        CREATE TABLE observations(i INTEGER PRIMARY KEY,raw TEXT);
        CREATE TABLE prefixes(h INTEGER PRIMARY KEY,parent,depth,choice,root,previous_root);
        CREATE TABLE potentials(i,p);
    ''')
    for i in range(6):
        r=dict(state_us=i,score=1,features=[0]*140+[1],mean=[1.]*9,covariance=oracle_identity,
               node=dict(frame_id=i,source_id='s',node_id=str(i),information_us=i,arrival_us=i))
        db.execute('insert into observations values(?,?)',(i,json.dumps(r)))
        db.executemany('insert into potentials values(?,?)',[(i,p) for p in range(-1,i)])
    db.executemany('insert into prefixes values(?,?,?,?,?,?)',[
        (1,0,1,-1,0,None),(2,1,2,0,0,1),(3,1,2,-1,1,None),(4,2,3,-1,2,None),
        (5,2,3,1,0,2),(6,3,3,0,0,1),(7,3,3,1,1,3),(8,5,4,2,0,5)])
    return db


oracle_identity=[[float(i==j) for i in range(9)] for j in range(9)]


def snapshot(kernel,h):
    groups,labels=kernel.groups(h)
    return list(labels),{root:[r['node']['node_id'] for r in rows] for root,rows in groups.items()}


class QuartetOptimization(unittest.TestCase):
    def test_sixteen_shard_program_and_step_totals(self):
        fixtures = Path(__file__).resolve().parent.parent/'V2V-fresh-state-multicore-20261125'
        sys.path.insert(0,str(fixtures))
        self.addCleanup(sys.path.remove,str(fixtures))
        from test_parallel_fresh_state import make_synthetic_database
        from optimize_historical_quartet import runtime_files
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name,body in runtime_files().items():
                (folder/name).write_text(body)
            path=folder/'fixture.sqlite'
            make_synthetic_database(path)
            db=sqlite3.connect(path)
            try:
                for i in range(4,32):
                    db.execute('INSERT INTO events SELECT ?,prediction,audit FROM events WHERE ordinal=?',(i,i%4))
                    for c in (3,8):
                        db.execute(f'INSERT INTO pc{c}_prefixes SELECT ?,parent,depth,choice,root,previous_root '
                                   f'FROM pc{c}_prefixes WHERE h=?',(i+1,i%4+1))
                        db.execute(f'INSERT INTO pc{c}_states SELECT ?,payload FROM pc{c}_states WHERE h=?',(i+1,i%4+1))
                db.commit()
            finally:
                db.close()
            (folder/'fixture_inspector.py').write_text("def inspect_numpy_blas(np):return [dict(interfaces=[dict(threads=1)])]\n")
            (folder/'main.py').write_text("""from pathlib import Path
from parallel_fresh_state import file_sha256,verify_parallel
if __name__=='__main__':
    db=Path('fixture.sqlite')
    oracle=Path('revised_oracle.py')
    log=[]
    result,e=verify_parallel(db,file_sha256(db),oracle,file_sha256(oracle),workers=16,
                             progress=log.append,blas_inspector_module='fixture_inspector')
    assert [result[k] for k in ('states','events','predictions')]==[64,32,64] and len(e['shards'])==16
    assert {r['rank'] for r in log}==set(range(16))
    assert all(r['rank_totals'][k]==e['independent_row_coverage'][k+'_by_rank'][r['rank']]
               for r in log for k in ('events','states','predictions'))
""")
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     QUARTET_RANK_AS=str(resource.getrlimit(resource.RLIMIT_AS)[0]))
            subprocess.run([sys.executable,'-B','main.py'],cwd=folder,env=env,check=True,timeout=60)

    def test_complete_database_control(self):
        fixtures = Path(__file__).resolve().parent.parent/'V2V-fresh-state-multicore-20261125'
        sys.path.insert(0, str(fixtures))
        self.addCleanup(sys.path.remove, str(fixtures))
        from test_parallel_fresh_state import make_synthetic_database
        from optimize_historical_quartet import runtime_files
        files = runtime_files()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/'revised_oracle.py'
            path.write_text(files[path.name])
            loader = {}
            exec(compile(files['bounded_kernel_oracle.py'], 'bounded_kernel_oracle.py','exec'), loader)
            for catalog in (True, False):
                db = folder/f'{catalog}.sqlite'
                make_synthetic_database(db,catalog=catalog)
                pin = hashlib.sha256(db.read_bytes()).hexdigest()
                baseline = oracle()
                candidate = loader['load_memory_bounded_oracle'](path, hashlib.sha256(path.read_bytes()).hexdigest())
                install(candidate)
                self.assertEqual(baseline.verify_database(db,pin), candidate.verify_database(db,pin))

    def test_rollback_and_repeated_handles(self):
        db=make_db()
        self.addCleanup(db.close)
        a,b=oracle(),oracle()
        install(b)
        baseline,candidate=a.Kernel(db,None),b.Kernel(db,None)
        handles=[8,3,6,7,5,0,4,4,1]+random.Random(42).choices(range(9),k=200)
        config=dict(ci_weight=.5,process_noise=.01,survival_per_second=.99,
                    birth_score=.1,prune_score=.1,max_age_us=100)
        for h in handles:
            self.assertEqual(snapshot(candidate,h),snapshot(baseline,h))
        for h in [8,6,7,4,0]:
            def detail(k):
                return json.dumps(k.outputs(h,10,config,'sequence',10),sort_keys=True,default=lambda x:x.tolist())
            self.assertEqual(detail(candidate),detail(baseline))

    def test_invalid_branches_are_rejected_by_both(self):
        for sql in ("update prefixes set parent=5 where h=5","update prefixes set previous_root=null where h=5",
                    "delete from potentials where i=2 and p=1","update prefixes set depth=2 where h=5",
                    "update prefixes set root=2 where h=5",
                    "update observations set raw=json_set(raw,'$.node.frame_id',0) where i=2"):
            with self.subTest(sql=sql):
                db=make_db()
                self.addCleanup(db.close)
                db.execute(sql)
                a,b=oracle(),oracle()
                install(b)
                for m in [a,b]:
                    k=m.Kernel(db,None)
                    snapshot(k,3)
                    with self.assertRaises(AssertionError):
                        snapshot(k,5)

    def test_limited_and_large_hosts(self):
        with self.assertRaises(ValueError):plan(8,128*GIB,GIB//4)
        with self.assertRaises(ValueError):plan(64,24*GIB,GIB)
        low=plan(32,44*GIB,GIB//5)
        high=plan(128,256*GIB,GIB//5)
        self.assertEqual(len(low['semantic_groups']),2)
        self.assertEqual(len(high['semantic_groups']),1)
        for p in (low,high):
            self.assertLessEqual(20*p['rank_bytes'],p['unit_bytes'])

    def test_limits_include_parent_cgroup(self):
        with TemporaryDirectory() as tmp:
            proc=Path(tmp)/'proc'
            mount=Path(tmp)/'cgroup'
            (proc/'self').mkdir(parents=True)
            (mount/'host'/'job').mkdir(parents=True)
            (proc/'meminfo').write_text(f'MemAvailable: {128*GIB//1024} kB\n')
            (proc/'self/cgroup').write_text('0::/host/job\n')
            (proc/'self/mountinfo').write_text(f'20 19 0:1 / {mount} ro - cgroup2 cgroup2 rw\n')
            for path,limit,used,quota in [(mount,'max','0','max'),(mount/'host',str(30*GIB),str(8*GIB),'2400000'),
                                          (mount/'host'/'job',str(60*GIB),str(GIB),'4800000')]:
                (path/'memory.max').write_text(limit)
                (path/'memory.current').write_text(used)
                (path/'cpu.max').write_text(quota+' 100000')
            with patch('quartet_resources.os.sched_getaffinity',return_value=set(range(64)),create=True):
                self.assertEqual(resources(proc),(24,22*GIB))


if __name__=='__main__':
    unittest.main()
