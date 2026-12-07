"""Synthetic immutable SQL grouping checks only; no real-state oracle run."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import sqlite3

import scoped_row_cache as candidate

HERE=Path(__file__).resolve().parent
ORACLE=Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py')


class Counted:
    def __init__(self,db):self.db=db;self.calls=0
    def execute(self,*args):self.calls+=1;return self.db.execute(*args)


def fixture(bad=None, tag='original'):
    db=sqlite3.connect(':memory:')
    for component in (0,1):
        p='pc%d_'%component
        db.execute('CREATE TABLE '+p+'observations(i INTEGER,raw TEXT)')
        db.execute('CREATE TABLE '+p+'prefixes(h INTEGER PRIMARY KEY,parent INTEGER,depth INTEGER,choice INTEGER,root INTEGER,previous_root INTEGER)')
        db.execute('CREATE TABLE '+p+'potentials(i INTEGER,p INTEGER)')
        rows=[{'node':{'source_id':s,'frame_id':f,'tag':tag+'-'+str(component)}}
              for s,f in [('vehicle','a'),('road','a'),('vehicle','b')]]
        if bad=='duplicate_frame':rows[2]['node']['frame_id']='a'
        db.executemany('INSERT INTO '+p+'observations VALUES(?,?)',[(i,json.dumps(r)) for i,r in enumerate(rows)])
        db.executemany('INSERT INTO '+p+'prefixes VALUES(?,?,?,?,?,?)',[(1,0,1,-1,0,None),(2,1,2,0,0,1),(3,2,3,0,0,2)])
        db.executemany('INSERT INTO '+p+'potentials VALUES(?,?)',[(0,-1),(1,0),(2,0)])
        if bad=='cycle':db.execute('UPDATE '+p+'prefixes SET parent=3 WHERE h=3')
        if bad=='missing_parent':db.execute('DELETE FROM '+p+'prefixes WHERE h=2')
        if bad=='depth':db.execute('UPDATE '+p+'prefixes SET depth=7 WHERE h=3')
        if bad=='root':db.execute('UPDATE '+p+'prefixes SET root=1 WHERE h=3')
        if bad=='previous':db.execute('UPDATE '+p+'prefixes SET previous_root=99 WHERE h=3')
        if bad=='choice':db.execute('UPDATE '+p+'prefixes SET choice=3 WHERE h=3')
        if bad=='missing_potential':db.execute('DELETE FROM '+p+'potentials WHERE i=1 AND p=0')
    db.execute('PRAGMA query_only=ON')
    return Counted(db)


def main():
    environment=dict(os.environ)
    assert candidate.sha(ORACLE)==candidate.ORIGINAL_SHA
    spec=importlib.util.spec_from_file_location('original_fresh_groups_synthetic',ORACLE)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    cls=original.Kernel
    plain=fixture();kernel=original.Kernel(plain,0)
    expected=[kernel.groups(3) for _ in range(20)]
    db=fixture()
    with candidate.bind_original_kernel_io(original) as proof:
        current=original.Kernel(db,0)
        actual=[current.groups(3) for _ in range(20)]
        assert actual==expected
        assert current.groups(0)==({},[])
        groups,labels=current.groups(3);groups[0].append({'caller_only':True});labels.append(999)
        assert current.groups(3)==expected[0]
        other=original.Kernel(db,1).groups(3)
        assert other[0][0][0]['node']['tag']=='original-1'
        second=fixture(tag='second_connection')
        assert original.Kernel(second,0).groups(3)[0][0][0]['node']['tag']=='second_connection-0'
        assert original.Kernel.groups is cls.groups and original.Kernel.outputs is cls.outputs
    assert original.Kernel is cls and proof['module_restored']
    assert db.calls < plain.calls
    rejected=[]
    for kind in ('cycle','missing_parent','depth','root','previous','choice','missing_potential','duplicate_frame'):
        errors=[]
        for mode in ('original','cached'):
            source=fixture(bad=kind)
            try:
                if mode=='original':original.Kernel(source,0).groups(3)
                else:
                    with candidate.bind_original_kernel_io(original):original.Kernel(source,0).groups(3)
            except AssertionError:
                errors.append(mode)
            else:raise AssertionError((kind,mode,'corrupt fixture admitted'))
            assert original.Kernel is cls
        assert errors==['original','cached'];rejected.append(kind)
    assert environment==dict(os.environ)
    assert not any(p['cached_numeric_results'] for p in [proof])
    value={'at':datetime.datetime.now().astimezone().isoformat(),'candidate_SHA':candidate.sha(HERE/'scoped_row_cache.py'),
           'control_SHA':candidate.sha(Path(__file__)),'original_oracle_SHA':candidate.ORIGINAL_SHA,
           'same_20_repeated_group_results':True,'baseline_SQL_calls':plain.calls,
           'cached_SQL_calls_including_extra_isolation_checks':db.calls,'proof':proof,
           'corrupt_fixtures_rejected_by_both':rejected,'caller_container_alias_isolation':True,
           'component_and_connection_isolation':True,'environment_unchanged':True,
           'old_parallel_worker_or_environment_policy_imported':False,
           'synthetic_only':True,'real_database_or_full_sequence_executed':False,
           'performance_or_full_sequence_qualification':False,'existing_tasks_changed':False}
    output=HERE/('synthetic-io-controls-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json')
    with output.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps({'output':str(output),'same_results':True,'corrupt_cases_rejected':len(rejected),
                     'baseline_SQL_calls':plain.calls,'cached_SQL_calls':db.calls}))


if __name__=='__main__':main()
