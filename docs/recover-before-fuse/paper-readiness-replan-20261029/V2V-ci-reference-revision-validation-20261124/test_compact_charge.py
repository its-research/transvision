from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest

from compact_charge_history import CompactHistory
from prepare_charge_quartet import FORESTS
from replay_activation_charges import ComponentHistory, selected_handles


class CompactChargeTest(unittest.TestCase):
    def test_branched_late_cached_work_and_materialized_roots(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript("""
        CREATE TABLE pc1_prefixes(h INTEGER,depth,parent,root,previous_root,sha);
        CREATE TABLE pc1_observations(i INTEGER,state_us,source,node_id,raw,score);
        """)
        db.execute("INSERT INTO pc1_prefixes VALUES(0,0,NULL,NULL,NULL,'sentinel')")
        for i,t in enumerate([10,30,20,20,40]):
            db.execute('INSERT INTO pc1_observations VALUES(?,?,?,?,?,?)',(i,t,0,str(t),bytes([t]),.9))
        for h,d,p,r,prev in [(1,1,0,0,None),(2,2,1,0,1),(3,3,2,0,2),(4,4,2,0,2),(5,5,4,4,None)]:
            db.execute('INSERT INTO pc1_prefixes VALUES(?,?,?,?,?,?)',(h,d,p,r,prev,str(h)))
        state = dict(max_age_us=100,survival_per_second=.9,birth_score=.3,prune_score=.1)
        for pin in FORESTS:
            src = (Path(__file__).parent/'resumed-activation-inputs'/(pin+'.py')).read_bytes()
            select = selected_handles(src,pin)
            for cached,charge in [(True,6),(False,9)]:
                ref = ComponentHistory(db,1,state)
                fast = CompactHistory(db,1,state,SimpleNamespace(visit=lambda k:None))
                branches = [dict(handle=h,sha256=str(h)) for h in (3,4,5)]
                row = dict(branches=branches,active=branches,output_handle=5,output_sha256='5',nodes=5)
                for t,expected in [(41,charge),(42,0),(150,0)]:
                    row.update(state_updates=expected,expired_output_only=t>140)
                    for h in (5,3,4,5):
                        self.assertEqual(tuple(select(ref,h,t)),tuple(fast.roots(h,t,select,include_materialized=True)))
                    ref.check_activation(t,row,select,cached)
                    fast.check_activation(t,row,select,cached)
                    self.assertEqual(fast.work.last_order,ref.work.last_order)
                with self.assertRaises(ValueError):
                    fast.check_activation(42,dict(row,state_updates=7,expired_output_only=False),select,cached)
                fast.release()
