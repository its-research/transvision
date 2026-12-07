"""Collect immutable completed-task artifacts; never fetch live SQLite files.

Requires the ClearML SDK environment. Does not enqueue or modify any task.
The destination must be a new directory; incomplete attempts are preserved.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
from urllib.parse import urlparse

from verify_paired_replay_outputs import check_terminal, sha, CLEARML_PROFILES

TASK = '7c9beb09c18e48999fd94e0047c81b74'
COLLECTION_PROFILES = dict(CLEARML_PROFILES)
COLLECTION_PROFILES['clearml-restart-installer'] = {
    'task': 'e765b10ffabb43ed8fdb6bbae1f3a224',
    'source': '1546d1d843b6db2d16005c56b4f2873c2704e9136fe2df9fd757072e4d2fcb16',
    'entry_point': 'restart-installer-validation.py',
}


def check_collection_terminal(task, kind):
    if kind != 'clearml-restart-installer':
        return check_terminal({'task': task}, kind)
    profile = COLLECTION_PROFILES[kind]
    assert task['id'] == profile['task']
    assert task['status'] == 'completed' and task.get('completed')
    assert task['last_worker'] in ('10.100.34.18-A100:gpu0,1,2,3', '10.100.34.18-A100:gpu4,5,6,7')
    assert task['script']['entry_point'] == profile['entry_point']
    assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == profile['source']
    required = {'result.json', 'native.so', 'threaded-source-manifest.json', 'restart-resource-observation.json'}
    assert required.issubset({a['key'] for a in task['execution']['artifacts'] if a.get('uri')})


def inventory(task, kind='clearml-projection'):
    check_collection_terminal(task, kind)
    result = []
    seen = set()
    reserved = {'terminal-before.json', 'terminal-after.json', 'byte-readback-receipt.json'}
    for artifact in task['execution']['artifacts']:
        key = artifact['key']
        if (not isinstance(key, str) or key in seen or key in ('.', '..') or key in reserved
                or key.endswith('.download-partial')
                or pathlib.PurePosixPath(key).name != key or '\\' in key):
            raise ValueError('unsafe or duplicate artifact name')
        seen.add(key)
        uri = artifact['uri']
        parsed = urlparse(uri)
        if (parsed.scheme != 'http' or parsed.hostname != '10.100.34.118'
                or parsed.port != 8081 or parsed.username or parsed.password):
            raise ValueError('artifact outside authorized ClearML file host')
        expected = artifact.get('hash', '')
        if not re.fullmatch('[0-9a-f]{64}', expected):
            raise ValueError('artifact has no authoritative SHA256')
        size = artifact.get('content_size')
        if type(size) is not int or size < 0:
            raise ValueError('artifact has no authoritative byte count')
        result.append({'key': key, 'uri': uri, 'sha256': expected, 'bytes': size})
    return sorted(result, key=lambda value: value['key'])


def collect(destination, kind='clearml-projection'):
    import requests
    from clearml.backend_api.session import Session
    session = Session()
    task_id = COLLECTION_PROFILES[kind]['task']

    def current():
        response = session.send_request(service='tasks', action='get_by_id', json={'task': task_id}).json()
        assert response['meta']['result_code'] == 200
        return response['data']['task']

    task = current()
    expected = inventory(task, kind)  # Fail before any download if not completed.
    destination.mkdir(parents=False, exist_ok=False)
    (destination / 'terminal-before.json').write_text(json.dumps({'task': task}, indent=2)+'\n')
    headers = session.add_auth_headers({})
    receipt = []
    for item in expected:
        partial = destination / (item['key'] + '.download-partial')
        h = hashlib.sha256()
        count = 0
        with requests.get(item['uri'], headers=headers, stream=True,
                          allow_redirects=False, timeout=(30, 60)) as response:
            if response.status_code != 200:
                raise ValueError('artifact download did not return HTTP 200')
            with partial.open('xb') as output:
                for block in response.iter_content(1024*1024):
                    output.write(block)
                    h.update(block)
                    count += len(block)
        assert count == item['bytes'] and h.hexdigest() == item['sha256'], 'download identity differs'
        assert sha(partial) == item['sha256'], 'full local byte readback differs'
        target = destination / item['key']
        if target.exists():
            raise ValueError('refusing to replace existing artifact')
        partial.rename(target)
        receipt.append(item)
    after = current()
    assert inventory(after, kind) == expected, 'terminal artifact inventory changed during readback'
    (destination / 'terminal-after.json').write_text(json.dumps({'task': after}, indent=2)+'\n')
    report = {'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'task_id': task_id, 'terminal_kind':kind, 'full_byte_readback': True, 'artifacts': receipt,
              'scientific_acceptance': False,
              'next': 'Independent full event/database verification and separate performance qualification'}
    (destination / 'byte-readback-receipt.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=pathlib.Path, required=True)
    parser.add_argument('--terminal-kind', choices=list(COLLECTION_PROFILES), default='clearml-projection')
    args = parser.parse_args()
    print(json.dumps(collect(args.destination, args.terminal_kind), indent=2))
