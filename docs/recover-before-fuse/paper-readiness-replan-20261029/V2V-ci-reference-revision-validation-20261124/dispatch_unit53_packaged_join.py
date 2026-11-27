"""Recover the registered unit 53 join and release it on an idle A100 group."""
import json
from urllib.request import Request

from prepare_control_census import (
    ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once,
)
from collect_verified_coverage import API, metadata_for, stage_frozen_semantic_entry

PARENT = 'f634e9aaa0944f8ea53e15484446bc7b'
QUALIFICATION = 'dacd10c8369843d19beb82d9dd8ac00d'
PARENT_SHA = 'a25e414505b140474ca705b6c1dee20efeb4dc0d1696c92be9d6cdc7e5108b83'


class Client(ClearML):
    def _api(self, method, payload):
        if method != 'tasks.edit':
            return super()._api(method, payload)
        request = Request(API + '/' + method, data=json.dumps(payload).encode(),
                          headers={'Authorization': self.authorization, 'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=180) as response:
            return json.load(response)['data']


def main():
    client = Client()
    qualification = client.get_task(QUALIFICATION)
    artifact = metadata_for(qualification, 'unit53-native-storage-preflight')
    raw = client.read_artifact(artifact)
    assert qualification['status'] == 'completed' and digest(raw) == artifact['hash']
    assert json.loads(raw)['admitted'] is True
    parent = client.get_task(PARENT)
    source = parent['script']['diff']
    guard = "assert worker in ('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7') and not sys.flags.optimize"
    assert source.count(guard) == 1 and digest(source.encode()) == PARENT_SHA
    source = stage_frozen_semantic_entry(source.replace(guard, guard.replace('ubuntu26-2', '10.100.34.18-A100')))
    compile(source, 'sealed_join.py', 'exec')
    pin = digest(source.encode())
    name = 'V2V unit 53 strict six-check source join on qualified A100 ' + pin[:12]
    task = register_derived_task(client, parent, name, 'strict_unit53_a100.py', source)
    assert task['container']['image'] == parent['container']['image']
    assert task['script']['requirements'] == parent['script']['requirements']
    path = ROOT.parent/'V2V-clearml-readbacks-20261124'/'unit53-a100-join-with-semantic-entry.json'
    save_once(path, encoded(dict(task=task['id'], parent=PARENT, source_sha256=pin, qualification=QUALIFICATION)))
    queue = enqueue_on_idle_four(client, task['id'], pool_hosts={'GPU4-A100': '10.100.34.18-A100'})
    print(task['id'], task['status'], queue)


if __name__ == '__main__':
    main()
