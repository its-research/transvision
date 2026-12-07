"""Use the actual sealed package size for both publication and registered-asset gates."""
import ast
import hashlib
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent


class NativePublicationSizeTests(unittest.TestCase):
    def setUp(self):
        self.raw=(HERE/'frozen-native-transport-candidate.tar').read_bytes()
        tree=ast.parse((HERE/'dispatch_native_once.py').read_text())
        self.conditions=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Assert) and any(isinstance(x,ast.Constant) and x.value=='bytes' for x in ast.walk(node.test)):
                self.conditions.append(compile(ast.Expression(node.test),'<frozen-dispatch-gate>','eval'))

    def test_actual_sealed_package_admitted_by_publication_record_gate(self):
        self.assertEqual(len(self.conditions),1)
        digest=hashlib.sha256(self.raw).hexdigest()
        self.assertTrue(eval(self.conditions[0],{'pub':{'bytes':len(self.raw),'sha256':digest},'PACKAGE_SHA':digest}))

    def test_old_boundary_package_size_rejected(self):
        digest=hashlib.sha256(self.raw).hexdigest()
        self.assertFalse(eval(self.conditions[0],{'pub':{'bytes':61440,'sha256':digest},'PACKAGE_SHA':digest}))

    def test_sha_mutation_rejected(self):
        digest=hashlib.sha256(self.raw).hexdigest()
        self.assertFalse(eval(self.conditions[0],{'pub':{'bytes':len(self.raw),'sha256':'0'*64},'PACKAGE_SHA':digest}))

    def test_publisher_actual_size_and_sha_match(self):
        tree=ast.parse((HERE/'publish_native_package_once.py').read_text())
        constants={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                   and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SHA','BYTES')}
        self.assertEqual(constants,{'SHA':hashlib.sha256(self.raw).hexdigest(),'BYTES':len(self.raw)})


if __name__=='__main__': unittest.main(verbosity=2)
