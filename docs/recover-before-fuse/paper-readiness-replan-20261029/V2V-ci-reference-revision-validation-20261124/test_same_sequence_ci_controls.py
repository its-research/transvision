"""Exercise the control receipt checks with manufactured SQLite histories."""
import copy
import json
import sqlite3
import unittest
from contextlib import closing

from same_sequence_ci_worker import BINDINGS_SHA, verify_control
from scan_ci_state_charges import inspect_component


def fixtures(late):
    stamps = [10, 30, 20] if late else [10, 30]
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript('''
            CREATE TABLE pc1_states(h INTEGER PRIMARY KEY, payload BLOB);
            CREATE TABLE pc1_prefixes(h INTEGER PRIMARY KEY, depth INTEGER, root INTEGER, previous_root INTEGER);
            CREATE TABLE pc1_observations(i INTEGER PRIMARY KEY, state_us INTEGER, source INTEGER, node_id TEXT);
        ''')
        orders = []
        for i, stamp in enumerate(stamps):
            name = f'n{i}'
            order = (stamp, 0, name)
            orders.append(order)
            last = max(orders)
            state = dict(mean=[1.0]*9, last_order=last, last_us=last[0])
            db.execute('INSERT INTO pc1_observations VALUES(?,?,?,?)', (i, *order))
            db.execute('INSERT INTO pc1_prefixes VALUES(?,?,?,?)', (100+i, i+1, 0, 99+i if i else None))
            db.execute('INSERT INTO pc1_states VALUES(?,?)', (100+i, json.dumps(state)))
        component = inspect_component(db, 1, 5 if late else 2)
    fields = ('retained_states', 'births', 'in_order', 'late_histories', 'late_history_steps',
              'committed_state_charges', 'reconstructed_state_charges')
    row = dict(unit=7, task='fake-producer', registered_db=dict(bytes=12, sha256='a'*64),
               case=dict(events=1, expected_original_factor_rows=len(stamps)), actual_manifest=dict(sha256='b'*64))
    csha = 'c'*64
    census = dict(unit=7, producer=row['task'], registered_db=row['registered_db'], bindings_sha256=BINDINGS_SHA,
                  events=1, observations=len(stamps), component_counts_reconciled=True, top_level_unmapped_states=0,
                  full_unit_acceptance=False, candidate_triggers_evaluated=False,
                  components=1, by_component=[component], totals={k: component[k] for k in fields})
    evidence = dict(kind='no_late_histories_in_reconciled_census', late_histories=0, intermediate_CI_calls=0,
                    numerical_replay_executed=False, nonpositive_intermediates=0)
    if late:
        evidence.update(kind='all_retained_late_histories_independently_recomputed', unit=7, late_histories=1,
                        intermediate_CI_calls=2, database=row['registered_db'], runtime_manifest_sha256='b'*64,
                        census_sha256=csha, numerical_replay_executed=True, max_abs_mean_error=0.0,
                        max_abs_covariance_error=0.0, all81_consistency_proven=False, full_unit_acceptance=False,
                        witness_controls={str(u):dict(positive_equal_input_control=True,
                                                     matches_frozen_full_mean_and_covariance=True) for u in (34,43)})
    return row, census, evidence, csha


class ControlReceipts(unittest.TestCase):
    def test_retained_histories_and_charges(self):
        for late in (False, True):
            row, census, proof, sha = fixtures(late)
            verify_control(row, census, proof, sha)
            self.assertEqual(census['totals']['reconstructed_state_charges'], 5 if late else 2)

    def test_wrong_source_or_missing_controls(self):
        row, census, proof, sha = fixtures(True)
        for change in (dict(database={}), dict(census_sha256='d'*64), dict(witness_controls={}),
                       dict(intermediate_CI_calls=1), dict(nonpositive_intermediates=3),
                       dict(max_abs_mean_error=float('nan'))):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                verify_control(row, census, dict(proof, **change), sha)

    def test_gaps_or_false_zero_histories(self):
        row, census, proof, sha = fixtures(True)
        changed = copy.deepcopy(census)
        changed['totals']['committed_state_charges'] -= 1
        with self.assertRaises(AssertionError):
            verify_control(row, changed, proof, sha)
        with self.assertRaises(AssertionError):
            verify_control(row, census, fixtures(False)[2], sha)


if __name__ == '__main__':
    unittest.main()
