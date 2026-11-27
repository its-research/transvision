import hashlib
import json
import sqlite3
import unittest

import numpy as np

from direct_ci_case import canonical
from resumed_ci_case import scan_resumed


class ResumedIntermediateChecks(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE observations(i,node_id,source,frame,detection_index,state_us,arrival_us,score,raw,sha);
            CREATE TABLE potentials(i,p,w);
            CREATE TABLE events(ordinal,event_id,audit);
            CREATE TABLE meta(k,v);
            CREATE TABLE component_catalog(component,live);
            INSERT INTO component_catalog VALUES(1,1);
            CREATE TABLE states(h,payload);
            CREATE TABLE pc1_states(h,payload);
            CREATE TABLE pc1_prefixes(h,depth,root,previous_root);
        """)
        mean = [0,0,0,2,1,1,0,0,0]
        cov = np.eye(9).tolist()
        factors = hashlib.sha256()
        for i,name in enumerate(('a','c','b')):
            node = dict(source_id=0,node_id=name,frame_id=str(i),arrival_us=10,information_us=10)
            raw = canonical(dict(sequence_id='s',state_us=10,node=node,score=1.,features=[0.]*203,
                                 mean=mean,covariance=cov,detection_index=i))
            sha = hashlib.sha256(raw).hexdigest()
            db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?)',(i,name,0,str(i),i,10,10,1.,raw,sha))
            db.execute('INSERT INTO potentials VALUES(?,-1,1)',(i,))
            factors.update(canonical([i,sha,[[-1,1]]])+b'\n')
        db.execute('CREATE TABLE pc1_observations AS SELECT * FROM observations')
        for h,depth,parent,last in [(1,1,None,'a'),(2,2,1,'c'),(3,3,2,'c'),(4,3,2,'c')]:
            payload=canonical(dict(mean=mean,covariance=cov,last_us=10,last_order=[10,0,last]))
            db.execute('INSERT INTO pc1_states VALUES(?,?)',(h,payload))
            db.execute('INSERT INTO pc1_prefixes VALUES(?,?,0,?)',(h,depth,parent))
        event='nominal-10hz:s:000000'
        audit=dict(event_id=event,sequence_id='s',previous_audit_sha256='0'*64,components=[dict(component=1,state_updates=5)],
                   state_updates=5,new_observations=3,observation_count=3,appended_rows=[[[-1,1]]]*3,
                   rescored_rows=[],factor_rows_sha256=factors.hexdigest())
        db.execute('INSERT INTO events VALUES(0,?,?)',(event,canonical(audit)))
        db.execute('INSERT INTO meta VALUES(?,?)',('state',canonical(dict(events=1,n=3,audit_sha256=hashlib.sha256(canonical(audit)).hexdigest()))))
        db.execute('INSERT INTO meta VALUES(?,?)',('config',canonical(dict(state=dict(ci_weight=.5,process_noise=.1)))))
        self.spec=dict(case=dict(unit=50,events=1,expected_original_factor_rows=3,sequence_id='s'),
                       database_sha256='fixture',archive={'key':'fixture'})
        self.receipt=dict(unit=50,events=1,database_sha256='fixture',archive={'key':'fixture'},full_unit_acceptance=False,
                          state_charges=5,retained_states=4)

    def run_check(self):
        # The fixture has identical inputs, identity covariance and zero elapsed time.
        # The checker still runs its independent linear QR at every logical step.
        env=dict(np=np,propagate=lambda a,A,dt,noise:(a,A),ci=lambda a,A,b,B,w:(a,A))
        return scan_resumed(self.db,self.spec,self.receipt,env,lambda m,C,s:np.linalg.cholesky(C))

    def test_cached_duplicate_counts_logical_steps(self):
        result=self.run_check()
        self.assertEqual((result['late_histories'],result['logical_late_ci_steps'],result['committed_state_charges']),(2,4,5))
        self.assertEqual(result['nonpositive_logical_steps'],0)

    def test_changed_component_input_rejected(self):
        self.db.execute("UPDATE pc1_observations SET raw=X'7b7d' WHERE i=2")
        with self.assertRaisesRegex(ValueError,'unbound observation'):
            self.run_check()

    def test_wrong_receipt_rejected(self):
        self.receipt['database_sha256']='other'
        with self.assertRaisesRegex(ValueError,'another archive'):
            self.run_check()
