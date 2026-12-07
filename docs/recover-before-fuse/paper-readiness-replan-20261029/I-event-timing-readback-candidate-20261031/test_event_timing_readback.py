"""Software-only full-cohort and tamper controls, with no replay/model calls."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from read_event_timings import canonical, read_cohort, summarize_repetitions, HERE


def write(path, value):
    raw = canonical(value)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class Controls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=HERE, prefix='synthetic-control-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.events = [dict(sequence_id='a' if i < 2 else 'b', event_id=str(i)) for i in range(3)]
        self.schedule = self.root / 'schedule.jsonl'
        raw = b''.join(canonical(e) + b'\n' for e in self.events)
        self.schedule.write_bytes(raw)
        self.schedule_sha = hashlib.sha256(raw).hexdigest()
        pins = json.loads((HERE / 'source-contract.json').read_bytes())['measurement_source_definitions']
        self.plan = dict(kind='rbf_paper_replay_v1', protocol={'fixture': True}, configuration={'method': 'geometry'},
                         cache_sha256='a' * 64, model_binding={}, scorer_signature='geometry-fixture',
                         events_sha256=hashlib.sha256(canonical(self.events)).hexdigest(), fixture=True,
                         source_sha256={k: v['sha256'] for k, v in pins.items()}, expected_events=3,
                         expected_sequences=['a', 'b'])
        self.timings = [dict(event=i, seconds=v) for i, v in enumerate([1., 2., 10.])]
        self.resources = dict(kind='rbf_resource_vector_v1', latency=dict(events=3, p50_seconds=2.,
                              p95_seconds=9.2, maximum_seconds=10., warmup_removed=False,
                              scope='complete_stream_step_including_scoring_replay_and_sql_commit'))
        self.receipt = dict(kind='rbf_paper_replay_receipt_v1', status='software_replay_completed', fixture=True,
                            completed_events=3, completed_sequences=['a', 'b'], files={})
        self.seal()

    def seal(self):
        for name, value in [('plan.json', self.plan), ('timings.json', self.timings), ('resources.json', self.resources)]:
            self.receipt['files'][name] = write(self.root / name, value)
        self.receipt_sha = write(self.root / 'receipt.json', self.receipt)

    def read(self):
        return read_cohort(self.root, self.receipt_sha, self.schedule, self.schedule_sha)

    def test_complete_cohort_keeps_all_events_and_returns_p99(self):
        r = self.read()
        self.assertEqual(r['timing']['events'], 3)
        self.assertEqual(r['timing']['total_seconds'], 13.)
        self.assertAlmostEqual(r['timing']['p99_seconds'], 9.84)
        self.assertAlmostEqual(r['timing']['events_per_summed_step_second'], 3/13)
        self.assertEqual(r['warmup_rows_removed'], 0)
        self.assertIsNone(r['process_wall_seconds'])
        self.assertIsNone(r['process_CPU_seconds'])
        self.assertIsNone(r['process_throughput_events_per_second'])
        self.assertFalse(r['formal_I1_or_paper_accepted'])

    def test_malformed_timing_cohorts_rejected(self):
        original = copy.deepcopy(self.timings)
        cases = [[], original[:-1], original + [original[0]], list(reversed(original)),
                 [dict(event=0, seconds=1), dict(event=0, seconds=2), original[2]],
                 [dict(event=False, seconds=1), *original[1:]],
                 [dict(event=0, seconds=-1), *original[1:]],
                 [dict(event=0, seconds=True), *original[1:]],
                 [dict(event=0, seconds='1'), *original[1:]],
                 [dict(event=0, seconds=1, warmup=False), *original[1:]]]
        for value in cases:
            with self.subTest(value=value):
                self.timings = value; self.seal()
                with self.assertRaises(ValueError): self.read()

    def test_nonfinite_raw_JSON_rejected(self):
        for token in ('NaN', 'Infinity', '-Infinity'):
            raw = ('[{"event":0,"seconds":' + token + '}]').encode()
            (self.root/'timings.json').write_bytes(raw)
            self.receipt['files']['timings.json'] = hashlib.sha256(raw).hexdigest()
            self.receipt_sha = write(self.root/'receipt.json', self.receipt)
            with self.assertRaises(ValueError): self.read()

    def test_zero_duration_does_not_invent_infinite_throughput(self):
        self.timings = [dict(event=i, seconds=0.) for i in range(3)]; self.seal()
        r = self.read()
        self.assertIsNone(r['timing']['events_per_summed_step_second'])
        self.assertTrue(r['timing']['zero_duration_throughput_not_invented'])

    def test_bound_artifact_tampering_rejected(self):
        for name in ('receipt.json', 'plan.json', 'timings.json', 'resources.json', 'schedule.jsonl'):
            file = self.root/name; raw = file.read_bytes(); file.write_bytes(raw + b' ')
            with self.assertRaises(ValueError): self.read()
            file.write_bytes(raw)

    def test_duplicate_JSON_key_rejected(self):
        raw = b'[{"event":0,"event":1,"seconds":1}]'
        (self.root/'timings.json').write_bytes(raw)
        self.receipt['files']['timings.json'] = hashlib.sha256(raw).hexdigest()
        self.receipt_sha = write(self.root/'receipt.json', self.receipt)
        with self.assertRaises(ValueError): self.read()

    def test_changed_coverage_source_status_and_warmup_rejected(self):
        cases = [('plan', 'events_sha256', 'b'*64), ('plan', 'expected_sequences', ['a']),
                 ('plan', 'expected_events', True), ('plan', 'fixture', False),
                 ('plan', 'source_sha256', {}), ('receipt', 'status', 'failed'),
                 ('receipt', 'completed_events', 2), ('receipt', 'completed_sequences', ['b']),
                 ('receipt', 'fixture', None)]
        for target, key, value in cases:
            d = getattr(self, target); old = d[key]; d[key] = value; self.seal()
            with self.assertRaises(ValueError): self.read()
            d[key] = old
        for key, value in [('warmup_removed', True), ('events', 2), ('scope', 'GPU kernel only')]:
            old = self.resources['latency'][key]; self.resources['latency'][key] = value; self.seal()
            with self.assertRaises(ValueError): self.read()
            self.resources['latency'][key] = old

    def test_symlink_read_rejected(self):
        file = self.root/'timings.json'; saved = file.read_bytes(); file.unlink()
        target = self.root/'renamed'; target.write_bytes(saved); file.symlink_to(target)
        with self.assertRaises(ValueError): self.read()

    def test_three_repetitions_statistics_and_no_isolation_claim(self):
        reports = []
        for scale in (1., 2., 3.):
            self.timings = [dict(event=i, seconds=scale*v) for i, v in enumerate((1., 2., 10.))]
            self.seal(); reports.append(self.read())
        r = summarize_repetitions(reports)
        self.assertEqual(r['per_repeat_summary_statistics']['total_seconds'], dict(mean=26., sample_standard_deviation=13.))
        self.assertFalse(r['formal_I1_or_paper_accepted'])
        self.assertTrue(r['quantile_statistics_are_not_pooled_event_quantiles'])
        with self.assertRaises(ValueError): summarize_repetitions(reports[:2])
        with self.assertRaises(ValueError): summarize_repetitions([reports[0]]*3)
        changed = copy.deepcopy(reports); changed[1]['repeated_run_identity']['model_binding'] = {'seed': 2027}
        with self.assertRaises(ValueError): summarize_repetitions(changed)

    def test_actual_CLI_preserves_previous_result(self):
        output = self.root / 'readback.json'
        command = [sys.executable, '-B', str(HERE/'read_event_timings.py'), '--replay', str(self.root),
                   '--receipt-sha256', self.receipt_sha, '--schedule', str(self.schedule),
                   '--schedule-sha256', self.schedule_sha, '--output', str(output)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = output.read_bytes()
        self.assertEqual(json.loads(raw)['timing']['events'], 3)
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(output.read_bytes(), raw)


if __name__ == '__main__':
    unittest.main()
