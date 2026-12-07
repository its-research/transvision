"""Mutation, rejection, eviction and scope controls for metadata-only caching."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'tools/event_track_v2x'))
from frozen_jump_json_cache_candidate import JumpJSON,bind_jump_json_cache


class Controls(unittest.TestCase):
    def test_fresh_list_and_no_cross_call_mutation(self):
        c=JumpJSON(json,4096,4);a=c.loads('[0, 999, -3]');a[0]=7;a.append(4)
        b=c.loads('[0, 999, -3]');d=c.loads('[0, 999, -3]')
        self.assertEqual(b,[0,999,-3]);self.assertIsNot(b,d);self.assertEqual(c.hits,2)

    def test_noninteger_and_nested_values_never_cached(self):
        c=JumpJSON(json,4096,4)
        for text in ('[true]','[null]','[1.0]','[[1]]','["1"]','{"a":1}'):
            a=c.loads(text);self.assertEqual(a,json.loads(text));c.loads(text)
        self.assertFalse(c.cache)

    def test_invalid_json_and_types_keep_errors(self):
        c=JumpJSON(json,4096,4)
        for value in ('[1,]','[foo]','[01]',None,7):
            with self.subTest(value=value):
                try:json.loads(value)
                except Exception as baseline:
                    with self.assertRaises(type(baseline)):c.loads(value)
                else:self.fail('fixture must be invalid')

    def test_keyword_hooks_and_bytes_delegate(self):
        c=JumpJSON(json,4096,4)
        self.assertEqual(c.loads('[123]',parse_int=str),['123'])
        self.assertEqual(c.loads(b'[123]'),[123]);self.assertFalse(c.cache)
        self.assertEqual(c.dumps([1]),json.dumps([1]))

    def test_empty_large_and_long_lists(self):
        c=JumpJSON(json,4096,4)
        self.assertEqual(c.loads('[]'),[]);self.assertEqual(c.loads('[]'),[])
        for text in (json.dumps(list(range(65))),json.dumps([10**500]*2)):
            self.assertEqual(c.loads(text),json.loads(text))
        self.assertEqual(len(c.cache),1)

    def test_bounded_eviction_and_clear(self):
        c=JumpJSON(json,2200,2)
        for i in range(200):self.assertEqual(c.loads(json.dumps([i,i+1])),[i,i+1])
        self.assertLessEqual(len(c.cache),2);self.assertLessEqual(c.peak,2200)
        c.clear();self.assertEqual(c.bytes,0);self.assertFalse(c.cache)

    def test_invalid_caps(self):
        for size,count in [(0,1),(True,1),(2*1024**2+1,1),(1024,1025)]:
            with self.subTest(size=size,count=count),self.assertRaises(ValueError):JumpJSON(json,size,count)

    def test_global_loader_unchanged_and_restore_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frozen.py';path.write_text('# synthetic module\n');h=hashlib.sha256(path.read_bytes()).hexdigest()
            module=SimpleNamespace(__file__=str(path),json=json);loader=json.loads
            with self.assertRaisesRegex(RuntimeError,'synthetic'):
                with bind_jump_json_cache(module,h) as c:
                    self.assertIs(json.loads,loader);self.assertIsNot(module.json,json)
                    module.json.loads('[1]');raise RuntimeError('synthetic')
            self.assertIs(module.json,json);self.assertEqual(c.bytes,0)

    def test_wrong_source_or_nested_binding_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frozen.py';path.write_text('# synthetic\n');h=hashlib.sha256(path.read_bytes()).hexdigest();module=SimpleNamespace(__file__=str(path),json=json)
            with self.assertRaises(ValueError):
                with bind_jump_json_cache(module,'0'*64):pass
            with bind_jump_json_cache(module,h):
                with self.assertRaises(ValueError):
                    with bind_jump_json_cache(module,h):pass


if __name__=='__main__':unittest.main()
