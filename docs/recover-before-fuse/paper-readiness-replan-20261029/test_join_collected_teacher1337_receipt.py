import copy
from pathlib import Path
import tempfile
import unittest
import json
import join_collected_teacher1337_receipt as join

P = Path(__file__).resolve().parent
RECEIPT = P/'teacher1337-first0055-terminal-collection-20261030T1340/first0055-complete-source-target-factor-readback.json'
ELEVEN = P/'original1337-eleven-targets-eleven-factors-current-source-join-20261030T1342.json'


class JoinedEvidence(unittest.TestCase):
    def test_actual0055_join_preserves_prior_rows_and_scope(self):
        old = join.checked_prior(join.audit.INDEX, join.audit.INDEX_SHA)
        original = copy.deepcopy(old)
        result = join.joined_index(old, RECEIPT)
        self.assertEqual(old, original)
        self.assertEqual(result['full_scoped_qualified_sequences'], 11)
        self.assertEqual(result['full_scoped_qualified_events'], 1254)
        self.assertEqual(result['full_scoped_qualified_labels'], 956391)
        self.assertEqual(result['factor_qualified_rows'], 32456)
        for oldrow, newrow in zip(old['rows'], result['rows']):
            if oldrow['sequence'] != '0055':
                self.assertEqual(oldrow, newrow)
        self.assertFalse(result['full46_accepted'])
        self.assertFalse(result['priority_training_admitted'])

    def test_existing0055_is_not_counted_twice(self):
        prior = join.checked_prior(ELEVEN, join.audit.sha(ELEVEN))
        with self.assertRaises(AssertionError):
            join.joined_index(prior, RECEIPT)

    def test_wrong_prior_digest_rejected(self):
        with self.assertRaises(AssertionError):
            join.checked_prior(join.audit.INDEX, '0'*64)

    def test_registered_source_inventory_mutations_rejected(self):
        for field, value in [('events', 198), ('original_final_model_forward_rows', 3122),
                             ('original_database_SHA', '0'*64), ('rank', 7)]:
            with self.subTest(field=field), tempfile.TemporaryDirectory(dir=P) as tmp:
                old = join.audit.load(join.audit.INDEX)
                next(r for r in old['rows'] if r['sequence']=='0055')[field] = value
                path = Path(tmp)/'changed-index.json'
                path.write_text(json.dumps(old))
                with self.assertRaises(AssertionError):
                    join.checked_prior(path, join.audit.sha(path))


if __name__ == '__main__':
    unittest.main()
