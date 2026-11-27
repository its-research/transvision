import io
import json
from datetime import datetime, timezone
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from prepare_control_census import digest, idle_queue
from prepare_unit53_archive_member import POOLS, WORKERS, source, validate_result
from unit53_archive_member_worker import compare_registered, database_member


def pack(members):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as bundle:
        for name, content in members:
            item = tarfile.TarInfo(name)
            item.size = len(content)
            bundle.addfile(item, io.BytesIO(content))
    return data.getvalue()


class ArchiveMemberReadback(unittest.TestCase):
    def run_pair(self, original_bytes):
        staged_bytes = b'SQLite format 3\0' + b'synthetic archived input'
        _, inputs, _ = source()
        inputs['expected_database'] = dict(bytes=len(staged_bytes), sha256=digest(staged_bytes))
        prep = json.dumps(dict(unit_index=53, original_database=inputs['expected_database'], original_database_head={'committed_events':68},
                               event_id=inputs['event'], committed_history_sha256=inputs['preceding_history_sha256'])).encode()
        staged = inputs['staged']
        staged['preparation_sha256'] = digest(prep)
        objects = {}
        for label, members in [('original', [(inputs['original']['member'], original_bytes)]),
                               ('staged', [(staged['preparation_member'], prep), (staged['member'], staged_bytes)])]:
            blob = pack(members)
            pin = inputs[label]['artifact']
            pin.update(bytes=len(blob), sha256=digest(blob))
            objects[(pin['task'], pin['key'])] = blob

        def fetch(task, key, pin, path):
            blob = objects.pop((task.id, key))
            self.assertEqual((pin['bytes'], pin['sha256']), (len(blob), digest(blob)))
            path.write_bytes(blob)

        with TemporaryDirectory() as work:
            result = compare_registered('fixture', WORKERS[0], inputs, Path(work), fetch,
                                        lambda task_id: SimpleNamespace(id=task_id))
        self.assertFalse(objects)
        return result, inputs

    def test_two_distinct_publications_match(self):
        result, inputs = self.run_pair(b'SQLite format 3\0' + b'synthetic archived input')
        validate_result(result, inputs, 'fixture', WORKERS[0])

    def test_changed_original_cannot_be_accepted(self):
        result, inputs = self.run_pair(b'SQLite format 3\0' + b'Xynthetic archived input')
        self.assertIs(result['database_bytes_match'], False)
        with self.assertRaises(AssertionError):
            validate_result(result, inputs, 'fixture', WORKERS[0])

    def test_duplicate_member_rejected(self):
        item = ('source53.sqlite', b'SQLite format 3\0' + b'fixture')
        with TemporaryDirectory() as work:
            p = Path(work)/'archive.tar.gz'
            p.write_bytes(pack([item, item]))
            with self.assertRaises(AssertionError):
                database_member(p, item[0])


class FourCardQueue(unittest.TestCase):
    def test_eight_card_overlap_and_other_queue_listeners(self):
        now = datetime.now(timezone.utc)
        q = dict(id='a', name='GPU4-A100', entries=[])
        h = POOLS[q['name']]
        free = dict(id=h+':gpu0,1,2,3', queues=[q], task=None, last_report_time=now.isoformat())
        busy = dict(id=h+':gpu0,1,2,3,4,5,6,7', queues=[], task={'id':'eight'}, last_report_time=now.isoformat())
        extra = dict(free, id='unlisted:gpu0,1,2,3')
        self.assertEqual(idle_queue([q], [free], now, pool_hosts=POOLS), q['id'])
        self.assertIsNone(idle_queue([q], [free,busy], now, pool_hosts=POOLS))
        self.assertIsNone(idle_queue([q], [free,extra], now, pool_hosts=POOLS))
        self.assertIsNone(idle_queue([dict(q, entries=[{'task':'earlier'}])], [free], now, pool_hosts=POOLS))
        self.assertIsNone(idle_queue([q], [free], now))


if __name__ == '__main__':
    unittest.main()

