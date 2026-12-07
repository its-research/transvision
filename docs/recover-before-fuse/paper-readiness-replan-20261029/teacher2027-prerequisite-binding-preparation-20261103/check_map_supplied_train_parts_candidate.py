"""UNEXECUTED synthetic mapping controls. Linux only; no real data/oracle."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import map_supplied_train_parts_candidate as target


class MappingControls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.expected, self.reports = [], []
        ordinal = 0
        for rank in range(8):
            rows = []
            for _ in range(6 if rank < 6 else 5):
                sid = '%04d' % ordinal
                events = 7400 if ordinal == 0 else 1
                db = hashlib.sha256(sid.encode()).hexdigest()
                original = dict(sequence_id=sid, events=events, nodes=2, database_sha256=db)
                self.expected.append(original)
                checks = dict(sequence_id=sid, database_sha256=db,
                              all_five_frozen_oracles_returned=rank == 0)
                for stage in target.STAGES:
                    checks[stage] = dict(synthetic_marker=stage)
                if rank:
                    checks.update(semantic_mode=target.NEW_MODE,
                                  all_five_original_semantic_standards_checked=True)
                    checks['fresh_state'].update(
                        paired_fresh_state_equivalence=dict(
                            mode=target.NEW_MODE, frozen_verify_database_body_executed=False,
                            frozen_fresh_history_pairing_executed=True, clean_child_exit=True,
                            qualification_sha256='a'*64, wrapper_sha256='b'*64),
                        independent_pair_provenance=dict(
                            qualification_sha256='a'*64, wrapper_sha256='b'*64))
                rows.append(dict(original, semantic_checks=checks))
                ordinal += 1
            self.reports.append(dict(verification=dict(
                rank=rank, world_size=8, plan_sha256=target.PLAN,
                final_model_sha256=target.MODEL, semantic_mode=target.NEW_MODE,
                paired_fresh_wrapper_sha256='b'*64, sequences=rows,
                bytes_events_factors_accepted=True, full_forest_accepted=False,
                paper_performance_complete=False)))

    def specs(self):
        specs = []
        for rank, report in enumerate(self.reports):
            path = Path(self.temp.name) / ('rank%d.json' % rank)
            raw = json.dumps(report).encode()
            path.write_bytes(raw)
            specs.append(dict(rank=rank, path=str(path), sha256=hashlib.sha256(raw).hexdigest()))
        return specs

    def test_mapping_preserves_original_stage_values(self):
        result = target.map_parts(self.specs(), self.expected)
        self.assertEqual(len(result['parts']), 46)
        self.assertFalse(result['teacher_prerequisite_qualified'])
        self.assertFalse(result['original_cohort_gate_executed'])
        self.assertEqual(result['parts'][0]['structure'],
                         self.reports[0]['verification']['sequences'][0]['semantic_checks']['structure'])

    def test_metadata_tampering_rejected(self):
        def model(r): r[1]['verification'].__setitem__('final_model_sha256', 'wrong')
        def duplicate(r): r[1]['verification']['sequences'][0].__setitem__('sequence_id', '0000')
        def missing(r): r[1]['verification']['sequences'].pop()
        def events(r): r[1]['verification']['sequences'][0].__setitem__('events', 99)
        def body(r): r[1]['verification']['sequences'][0]['semantic_checks'].__setitem__('all_five_frozen_oracles_returned', True)
        def stage(r): r[1]['verification']['sequences'][0]['semantic_checks'].pop('causal')
        def pair(r): r[1]['verification']['sequences'][0]['semantic_checks']['fresh_state']['independent_pair_provenance'].__setitem__('qualification_sha256', 'wrong')
        original = copy.deepcopy(self.reports)
        for mutate in (model, duplicate, missing, events, body, stage, pair):
            with self.subTest(mutation=mutate.__name__):
                self.reports = copy.deepcopy(original)
                mutate(self.reports)
                with self.assertRaises((ValueError, KeyError)):
                    target.map_parts(self.specs(), self.expected)

    def test_raw_source_SHA_tampering_rejected(self):
        specs = self.specs()
        Path(specs[0]['path']).write_bytes(b'{}')
        with self.assertRaises(ValueError):
            target.map_parts(specs, self.expected)

    def test_original_admission_not_inferred_from_reports(self):
        expected = copy.deepcopy(self.expected)
        expected[0]['database_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            target.map_parts(self.specs(), expected)


if __name__ == '__main__':
    if sys.platform != 'linux' or sys.flags.optimize:
        raise SystemExit('Linux non-optimized Python only')
    unittest.main()
