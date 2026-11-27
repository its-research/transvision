import unittest
from unittest.mock import patch

import handoff_independent_units81 as handoff


class CorrectedArchiveHandoff(unittest.TestCase):
    def setUp(self):
        self.client = object()
        self.spec = dict(unit=41, producer=handoff.CORRECTED_41_PRODUCER, events=310, factor_rows=39651)
        self.receipt = dict(self.spec, archive=dict(handoff.CORRECTED_41_ARCHIVE),
                            all_event_ids_and_serialized_outputs_verified=True)
        seal = handoff.CORRECTED_41_ARCHIVE
        self.archive = dict(key='unit41-complete-resume', content_size=seal['bytes'], hash=seal['sha256'])
        producer = dict(id=self.spec['producer'], execution=dict(artifacts=[
            self.archive, dict(key='unit41-independent-archive-readback')]))
        self.enterContext(patch.object(handoff, 'artifact_task', return_value=producer))
        self.enterContext(patch.object(handoff, 'read_doc', return_value=self.receipt))

    def test_runtime_archive_resolves_without_static_field(self):
        handoff.verify_case_sources(self.client, self.spec, {})
        self.assertFalse(handoff.ready_case(self.client, self.spec))

    def test_registered_archive_and_receipt_must_match_the_corrected_archive(self):
        self.archive['hash'] = '0' * 64
        self.receipt['archive']['sha256'] = self.archive['hash']
        with self.assertRaises(AssertionError):
            handoff.verify_case_sources(self.client, self.spec, {})

    def test_disagreement_with_readback_or_supplied_static_field_fails(self):
        with self.assertRaises(AssertionError):
            handoff.verify_case_sources(self.client, dict(self.spec, archive={}), {})
        self.receipt['archive']['bytes'] += 1
        with self.assertRaises(AssertionError):
            handoff.verify_case_sources(self.client, self.spec, {})


if __name__ == '__main__':
    unittest.main()
