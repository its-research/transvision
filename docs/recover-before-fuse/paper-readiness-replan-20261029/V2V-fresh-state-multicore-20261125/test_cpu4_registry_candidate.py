import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cpu4_join_candidate as adapter
import cpu4_registry_candidate as registry
from test_cpu4_join_candidate import config

ROOT = Path(__file__).resolve().parent


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.parent, self.child, self.old, self.passed = 'a'*32, 'b'*32, 'c'*32, 'd'*32
        self.original = (ROOT/'original-join-pair41.py').read_text()
        self.cfg = config([41])
        candidate_source = '# synthetic CPU4 task\n'
        self.cfg['tasks']['1'*32] = registry.digest(candidate_source.encode())
        source = registry.derive_registered_source(self.original, [41], self.cfg, lambda s:s)
        parent_pin = registry.digest(self.original.encode())
        self.record = registry.make_record(self.parent, parent_pin, self.child,
            registry.digest(source.encode()), [41], self.cfg)
        control_source = (ROOT/'cpu4_full_unit0_control.py').read_text()
        self.tasks = {
            self.parent: dict(id=self.parent,status='created',project='p',container={'image':'x'},
                script=dict(diff=self.original,requirements={'pip':'frozen'})),
            self.child: dict(id=self.child,status='created',project='p',parent=self.parent,container={'image':'x'},
                script=dict(diff=source,requirements={'pip':'frozen'})),
            self.old: dict(id=self.old,status='created'),
            self.passed: dict(id=self.passed,status='completed'),
            '1'*32: dict(id='1'*32,script=dict(diff=candidate_source)),
            adapter.CONTROL_TASK: dict(id=adapter.CONTROL_TASK,status='completed',script=dict(diff=control_source),
                execution=dict(artifacts=[dict(key='cpu4-full-unit0-qualification',content_size=12345,hash='4'*64)])),
        }
        self.parents = {self.parent:([41],parent_pin)}
        self.legacy = {self.old:([41],'0'*64), self.passed:([53],'5'*64)}

    def run_overlay(self, folder, candidate=None):
        return registry.overlay(Path(folder), self.tasks.__getitem__, self.legacy,
                                self.parents, lambda s:s, self.record if candidate is None else candidate)

    def test_registration_replaces_pending_join_and_keeps_completed_53(self):
        with TemporaryDirectory() as tmp:
            result = self.run_overlay(tmp)
            self.assertNotIn(self.old,result)
            self.assertEqual(result[self.passed],([53],'5'*64))
            self.assertEqual(result[self.child],([41],self.record['source_sha256']))
            registry.register(Path(tmp),self.record,self.tasks.__getitem__,self.legacy,self.parents,lambda s:s)
            result2 = registry.overlay(Path(tmp),self.tasks.__getitem__,result,self.parents,lambda s:s)
            self.assertEqual(result,result2)

    def test_rejects_wrong_source_wrapper_task_and_duplicate_units(self):
        mutations = []
        d=copy.deepcopy(self.record);d['source_sha256']='0'*64;mutations.append(d)
        d=copy.deepcopy(self.record);d['config']['production_entry_sha256']='0'*64;mutations.append(d)
        d=copy.deepcopy(self.record);d['task']='e'*32;mutations.append(d)
        d=copy.deepcopy(self.record);d['units']=[41,41];mutations.append(d)
        for mutation in mutations:
            with TemporaryDirectory() as tmp, self.assertRaises((AssertionError,KeyError)):
                self.run_overlay(tmp,mutation)
        self.tasks['1'*32]['script']['diff'] += '# mutation'
        with TemporaryDirectory() as tmp, self.assertRaises(AssertionError):
            self.run_overlay(tmp)

    def test_rejects_second_registration_for_same_unit(self):
        with TemporaryDirectory() as tmp:
            registry.register(Path(tmp),self.record,self.tasks.__getitem__,self.legacy,self.parents,lambda s:s)
            record=copy.deepcopy(self.record);record['task']='e'*32
            self.tasks['e'*32]={**self.tasks[self.child],'id':'e'*32}
            with self.assertRaises(AssertionError):
                self.run_overlay(tmp,record)

    def test_refuses_replacing_an_already_active_or_completed_legacy_join(self):
        for status in ['in_progress','completed']:
            self.tasks[self.old]['status']=status
            with TemporaryDirectory() as tmp, self.assertRaises(AssertionError):
                self.run_overlay(tmp)


if __name__=='__main__':
    unittest.main()
