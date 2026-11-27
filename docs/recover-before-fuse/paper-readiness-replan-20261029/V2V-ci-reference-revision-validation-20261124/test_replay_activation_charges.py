import unittest

from replay_activation_charges import ActivationCharges, Observation


class ActivationChargeTests(unittest.TestCase):
    def setUp(self):
        # Alternative handles 3/4 have byte-identical observations. Handle 5
        # shares their first observation and diverges on its second.
        self.records = {1: Observation(None,(10,0,'a'),b'A'), 2: Observation(1,(30,0,'c'),b'C'),
                        3: Observation(2,(20,1,'b'),b'B'), 4: Observation(2,(20,1,'b'),b'B'),
                        5: Observation(2,(21,1,'x'),b'X'), 6: Observation(2,(20,1,'b'),b'B')}
        self.replay = ActivationCharges(self.records.__getitem__)

    def test_cached_and_uncached_paths(self):
        for cached, expected in [(True, 7), (False, 11)]:
            replay = ActivationCharges(self.records.__getitem__)
            replay.begin(cached)
            for h in (3,4,5,3):
                replay.materialize(h)
            replay.verify(expected)

    def test_activation_reset_retains_materialized_states(self):
        self.replay.begin(True)
        self.replay.materialize(3)
        self.replay.verify(5)
        self.replay.begin(True)
        self.replay.materialize(3)
        self.replay.verify(0)
        self.replay.materialize(4)
        self.replay.verify(3)
        self.replay.begin(False)
        self.replay.materialize(6)
        self.replay.verify(3)

    def test_cycle_and_forged_charge(self):
        self.replay.begin(False)
        self.records[2] = Observation(3,(30,0,'c'),b'C')
        with self.assertRaises(ValueError):
            self.replay.materialize(2)
        with self.assertRaises(ValueError):
            self.replay.verify(1)


class ProductionTraversalTests(unittest.TestCase):
    def test_frozen_filters_and_branch_order(self):
        import json
        import sqlite3
        from pathlib import Path
        from replay_activation_charges import ComponentHistory, selected_handles

        frozen = (Path(__file__).resolve().parents[2] / 'V2V-state-before-filter-optimization-20261027'
                  / 'full-unit4-retry-preparation/local-overlay-source-check-v1')
        member = 'transvision/models/event_track_v2x/persistent_forest.py'
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE pc1_prefixes(h,depth,parent,root,previous_root,sha);
            INSERT INTO pc1_prefixes VALUES (1,1,0,0,NULL,'a'),(2,2,1,1,NULL,'b');
            CREATE TABLE pc1_observations(i,state_us,source,node_id,raw,score);
            INSERT INTO pc1_observations VALUES (0,100,0,'a',X'01',0.01),(1,100,0,'b',X'02',0.9);
        """)
        config = dict(max_age_us=10, survival_per_second=1., birth_score=.5, prune_score=.1)
        for version, path, expected in [
            ('original', frozen/'original-persistent_forest-source-preserved.py', 2),
            ('actual', frozen/'runtime'/member, 1),
        ]:
            pins = json.loads((frozen/f'{version}-runtime-manifest.json').read_text())
            src = path.read_bytes()
            select = selected_handles(src, pins['sources'][member]['sha256'])
            with self.assertRaises(ValueError):
                selected_handles(src+b' ', pins['sources'][member]['sha256'])
            for beam in (True, False):
                history = ComponentHistory(db,1,config)
                active = [dict(handle=2,sha256='b'),dict(handle=1,sha256='a')]
                audit = dict(active=active,output_handle=2,output_sha256='b',nodes=2,
                             expired_output_only=False,state_updates=expected)
                if beam:
                    audit.update(full_model_support_still_in_beam=False,merge_retained_beams_only=False,
                                 branches=[dict(handle=2),dict(handle=1)])
                else:
                    audit['branches'] = list(reversed(active))
                history.check_activation(100,audit,select,False)
                history.check_activation(111,dict(audit,expired_output_only=True,state_updates=0),select,True)
                with self.assertRaises(ValueError):
                    history.check_activation(100,dict(audit,branches=audit['branches'][::-1]),select,True)
                if beam:
                    with self.assertRaises(ValueError):
                        history.check_activation(100,dict(audit,merge_retained_beams_only=True),select,True)

    def test_bound_archive_replay(self):
        import hashlib
        import json
        from pathlib import Path
        import sqlite3
        from replay_activation_charges import replay_archive

        def digest(data):
            return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

        root = (Path(__file__).resolve().parents[2]/'V2V-state-before-filter-optimization-20261027'
                /'full-unit4-retry-preparation/local-overlay-source-check-v1')
        name = 'original-persistent_forest-source-preserved.py'
        config = dict(state=dict(max_age_us=10))
        interval = dict(first=0,last=0,config=config,forest_path=name,cached=False,
                        forest_sha256=hashlib.sha256((root/name).read_bytes()).hexdigest())
        zero = '0'*64
        case = dict(sequence_id='example',events=1,expected_original_factor_rows=1)
        prediction = dict(sequence_id='example',previous_commit_sha256=zero,box_reference_timestamp_us=100)
        prediction['commit_sha256'] = digest(prediction)
        branch = dict(handle=1,sha256='a')
        row = dict(component=1,nodes=1,active=[branch],branches=[branch],output_handle=1,
                   output_sha256='a',expired_output_only=False,state_updates=1)
        audit = dict(event_id='0',sequence_id='example',previous_audit_sha256=zero,
                     prediction_sha256=prediction['commit_sha256'],configuration_sha256=digest(config),
                     components=[row],state_updates=1)
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE component_catalog(component);
            INSERT INTO component_catalog VALUES (1);
            CREATE TABLE pc1_prefixes(h,depth,parent,root,previous_root,sha);
            INSERT INTO pc1_prefixes VALUES (1,1,0,0,NULL,'a');
            CREATE TABLE pc1_observations(i,state_us,source,node_id,raw,score);
            INSERT INTO pc1_observations VALUES (0,100,0,'a',X'01',1);
            CREATE TABLE pc1_states(h,payload);
            CREATE TABLE events(ordinal,event_id,prediction,audit);
            CREATE TABLE meta(k,v);
        """)
        db.execute('INSERT INTO pc1_states VALUES(?,?)',(1,json.dumps(dict(last_order=[100,0,'a']))))
        db.execute('INSERT INTO events VALUES(0,?,?,?)',('0',json.dumps(prediction),json.dumps(audit)))
        db.execute('INSERT INTO meta VALUES(?,?)',('state',json.dumps(dict(events=1,n=1,
                   audit_sha256=digest(audit),prediction_sha256=prediction['commit_sha256']))))
        result = replay_archive(db,case,[interval],root)
        self.assertEqual((result['state_charges'],result['retained_states']),(1,1))
        with self.assertRaises(ValueError):
            replay_archive(db,case,[],root)
        db.execute('DELETE FROM pc1_states')
        with self.assertRaises(ValueError):
            replay_archive(db,case,[interval],root)

    def test_shared_prefix_cache_matches_both_frozen_filters(self):
        import hashlib
        import sqlite3
        from pathlib import Path
        from types import SimpleNamespace
        from charge_branch_cache import ReusedBranches
        from prepare_charge_quartet import FORESTS
        from replay_activation_charges import ComponentHistory, selected_handles

        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE pc1_prefixes(h INTEGER PRIMARY KEY,depth,parent,root,previous_root,sha);
            CREATE TABLE pc1_observations(i INTEGER PRIMARY KEY,state_us,source,node_id,raw,score);
        """)
        for i in range(5):
            db.execute('INSERT INTO pc1_observations VALUES(?,?,?,?,?,?)',
                       (i,10*i,0,str(i),bytes([i]),[.6,.75,.2,.01,.9][i]))
        for h, depth, parent, root, prior in [(1,1,0,0,None),(2,2,1,1,None),(3,3,2,0,1),
                                               (4,4,2,0,1),(5,5,4,1,2)]:
            db.execute('INSERT INTO pc1_prefixes VALUES(?,?,?,?,?,?)',(h,depth,parent,root,prior,str(h)))
        config = dict(max_age_us=80, survival_per_second=.9, birth_score=.5, prune_score=.1)
        steps = SimpleNamespace(visit=lambda counter:None)
        branches = [dict(handle=h,sha256=str(h)) for h in (3,4,5)]
        base = dict(active=branches,branches=branches,output_handle=5,output_sha256='5',nodes=5)
        for pin in FORESTS:
            data = (Path(__file__).parent/'resumed-activation-inputs'/(pin+'.py')).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),pin)
            select = selected_handles(data,pin)
            original = ComponentHistory(db,1,config)
            fast = ReusedBranches(db,1,config,steps)
            for time, threshold in [(45,.5),(45,.8),(100,.5),(125,.5)]:
                for history in (original,fast):
                    history.config.state.birth_score=threshold
                audit=dict(base,expired_output_only=time-40>config['max_age_us'])
                selected=[]
                if not audit['expired_output_only']:
                    for h in (3,4,5):
                        selected.extend(select(original,h,time))
                got=[]
                fast.work.materialize=got.append
                fast.check_activation(time,dict(audit,state_updates=0),select,True)
                self.assertEqual(got,selected)
