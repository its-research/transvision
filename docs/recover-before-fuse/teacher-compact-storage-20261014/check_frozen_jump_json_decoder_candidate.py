"""Differential controls for standard-decoder wrapper reduction."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
if (HERE / 'frozen_jump_json_decoder_candidate.py').is_file():
    sys.path.insert(0, str(HERE))
else:
    sys.path.insert(0, str(HERE.parents[2] / 'tools/event_track_v2x'))
from frozen_jump_json_decoder_candidate import JumpJSONDecoder, bind_jump_json_decoder


class Controls(unittest.TestCase):
    def setUp(self):
        self.proxy = JumpJSONDecoder()

    def compare(self, value, **kwargs):
        try:
            original = json.loads(value, **kwargs)
        except Exception as error:
            with self.assertRaises(type(error)) as caught:
                self.proxy.loads(value, **kwargs)
            self.assertEqual(str(caught.exception), str(error))
            for field in ('pos', 'lineno', 'colno', 'doc'):
                self.assertEqual(getattr(caught.exception, field, None), getattr(error, field, None))
        else:
            actual = self.proxy.loads(value, **kwargs)
            # Canonical serialization retains negative zero and nonfinite tokens.
            self.assertEqual(json.dumps(actual), json.dumps(original))
            self.assertEqual(type(actual), type(original))

    def test_valid_values_and_whitespace(self):
        for text in ('[]', '[0,-0,-0.0,1e20,1E-3]', '[NaN, Infinity, -Infinity]',
                     '[true,false,null]', '["a\\n", "\\ud800", "\\u0030"]',
                     '[[1], {"x":2,"x":3}]', ' [1]', '[1] ', '\n[1]\r\n',
                     '42', 'null', '{}', '[' + '1,' * 300 + '2]'):
            with self.subTest(text=text):
                self.compare(text)

    def test_invalid_input_preserves_exception(self):
        for text in ('', '[', '[,]', '[1,]', '[01]', '[+1]', '[.1]', '[1e]',
                     '["\x00"]', '["\\x"]', '[1] [2]', '[1][2]', '\ufeff[1]',
                     '[NaN,]', '[[[]]', '[1]\x00', None, 2, True, [], b'\xff'):
            with self.subTest(text=text):
                self.compare(text)

    def test_hooks_and_bytes_use_original(self):
        self.compare('[1]', parse_int=str)
        self.compare('[1.5]', parse_float=str)
        self.compare('[NaN]', parse_constant=str)
        self.compare('[{"a":1}]', object_pairs_hook=list)
        self.compare('[{"a":1}]', object_hook=lambda obj: list(obj))
        for value in (b'[1]', bytearray(b'[1]'), '[1]'.encode('utf-16')):
            self.compare(value)

    def test_every_result_is_fresh(self):
        first = self.proxy.loads('[[1], {"x":[2]}]')
        first[0].append(3)
        first[1]['x'].append(4)
        self.assertEqual(self.proxy.loads('[[1], {"x":[2]}]'), [[1], {'x':[2]}])

    def test_integer_list_sweep(self):
        for size in range(65):
            values = [(-1) ** i * i ** 3 for i in range(size)]
            self.compare(json.dumps(values))
            self.compare(json.dumps(values, separators=(',', ':')))

    def test_binding_scope_restoration_and_pins(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as directory:
            path = Path(directory) / 'module.py'
            path.write_text('# synthetic frozen module\n')
            pin = hashlib.sha256(path.read_bytes()).hexdigest()
            module = SimpleNamespace(__file__=str(path), json=json)
            loader = json.loads
            with self.assertRaises(ValueError):
                with bind_jump_json_decoder(module, '0' * 64):
                    pass
            with self.assertRaisesRegex(RuntimeError, 'synthetic'):
                with bind_jump_json_decoder(module, pin):
                    self.assertIs(json.loads, loader)
                    self.assertIs(module.json.dumps, json.dumps)
                    with self.assertRaises(ValueError):
                        with bind_jump_json_decoder(module, pin):
                            pass
                    raise RuntimeError('synthetic')
            self.assertIs(module.json, json)


if __name__ == '__main__':
    unittest.main()
