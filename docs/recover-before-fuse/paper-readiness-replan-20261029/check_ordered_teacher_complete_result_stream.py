"""Synthetic protocol controls only; never reads real experiment input."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    'stream_candidate', Path(__file__).with_name('ordered_teacher_complete_result_stream.py'))
stream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stream)


class Controls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.record = {'probe_witness': {'before_sha256': 'a'*64,
                                         'after_sha256': 'b'*64}}
        self.refs = ['a'*64, 'b'*64]

    def write(self, name, rows=2, result=None):
        path = self.root/name
        writer = stream.CompleteResultStream(path)
        for _ in range(rows):
            writer.append(self.record, {'event': 1}, {'budget': 256}, self.refs,
                          {'vector': [1.0, 2.0]} if result is None else result)
        writer.close()
        return path

    def test_full_identical_values(self):
        a, b = self.write('a'), self.write('b')
        self.assertEqual(stream.compare_complete_streams(a,b,2)['complete_candidates'],2)

    def test_value_difference_rejected(self):
        a,b=self.write('a'),self.write('b',result={'vector':[1.0,2.00000000001]})
        with self.assertRaises(ValueError):stream.compare_complete_streams(a,b,2)

    def test_truncation_rejected(self):
        a,b=self.write('a'),self.write('b',rows=1)
        with self.assertRaises(ValueError):stream.compare_complete_streams(a,b,2)

    def test_extra_identical_rows_rejected(self):
        a,b=self.write('a'),self.write('b')
        with self.assertRaises(ValueError):stream.compare_complete_streams(a,b,1)

    def test_reordered_ordinal_rejected_even_both_sides_equal(self):
        a,b=self.write('a'),self.write('b')
        lines=a.read_bytes().splitlines(keepends=True)
        raw=b''.join(reversed(lines));a.write_bytes(raw);b.write_bytes(raw)
        with self.assertRaises(ValueError):stream.compare_complete_streams(a,b,2)

    def test_noncanonical_equal_streams_rejected(self):
        a,b=self.write('a'),self.write('b')
        raw=a.read_bytes().replace(b'"ordinal":',b'"ordinal": ')
        a.write_bytes(raw);b.write_bytes(raw)
        with self.assertRaises(ValueError):stream.compare_complete_streams(a,b,2)

    def test_missing_witness_rejected(self):
        writer=stream.CompleteResultStream(self.root/'bad')
        self.addCleanup(writer.file.close)
        with self.assertRaises(ValueError):
            writer.append(self.record,{}, {},self.refs[:1],{})

    def test_duplicate_witness_rejected(self):
        writer=stream.CompleteResultStream(self.root/'bad')
        self.addCleanup(writer.file.close)
        with self.assertRaises(ValueError):
            writer.append(self.record,{}, {},self.refs+self.refs,{})

    def test_nonfinite_result_rejected(self):
        writer=stream.CompleteResultStream(self.root/'bad')
        self.addCleanup(writer.file.close)
        with self.assertRaises(ValueError):
            writer.append(self.record,{}, {},self.refs,{'x':float('nan')})

    def test_no_overwrite(self):
        self.write('a')
        with self.assertRaises(FileExistsError):stream.CompleteResultStream(self.root/'a')

    def test_closed_writer_rejected(self):
        writer=stream.CompleteResultStream(self.root/'a');writer.close()
        with self.assertRaises(ValueError):writer.append(self.record,{}, {},self.refs,{})
        with self.assertRaises(ValueError):writer.close()

    def test_boolean_coverage_rejected(self):
        a,b=self.write('a'),self.write('b')
        with self.assertRaises(ValueError):stream.compare_complete_streams(a,b,True)


if __name__ == '__main__':
    unittest.main()
