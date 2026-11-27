"""Synthetic Linux controls for exact address binding and complete byte reads."""
from pathlib import Path
import copy
import hashlib
import io
import json
import sys
import tempfile
from types import SimpleNamespace
import explicit_cache_v2_transport as route


def rejected(call):
    try:
        call()
    except (AssertionError, FileExistsError):
        return
    raise AssertionError('Invalid transport accepted')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    registered = dict(task=route.CACHE['task'], key='cache-v2', bytes=route.CACHE['size'],
        sha256=route.CACHE['sha'], url='http://10.100.35.118:8081/Thesis/Recover-Before-Fuse/Training/name.'
        + route.CACHE['task'] + '/artifacts/cache-v2/cache-v2.tar.gz')
    assert route.transport_url(route.CACHE, registered) == registered['url'].replace('10.100.35.118', '10.100.34.118')
    negative = 0
    for key, value in [('task', '0'*32), ('key', 'other'), ('bytes', 1), ('sha256', '0'*64)]:
        bad = dict(registered, **{key: value})
        rejected(lambda: route.transport_url(route.CACHE, bad)); negative += 1
    for value in [registered['url'].replace('http:', 'https:'), registered['url'].replace('35.118', '34.118'),
                  registered['url'] + '?x=1', registered['url'] + '#x',
                  registered['url'].replace('http://', 'http://user:pass@'),
                  registered['url'].replace('/cache-v2.tar.gz', '/other.tar.gz'),
                  registered['url'].replace(route.CACHE['task'], '0'*32)]:
        rejected(lambda: route.transport_url(route.CACHE, dict(registered, url=value))); negative += 1
    bad = dict(route.CACHE, sha='0'*64)
    rejected(lambda: route.transport_url(bad, registered)); negative += 1
    payload = b'unchanged original bytes' * 53
    digest = hashlib.sha256(payload).hexdigest()
    with tempfile.TemporaryDirectory(prefix='rbf-cache-route-controls-') as folder:
        root = Path(folder)
        def response(raw, code=200, encoding='identity'):
            return SimpleNamespace(status_code=code, headers={'Content-Encoding': encoding}, raw=io.BytesIO(raw))
        assert route.copy_response(response(payload), root/'valid', len(payload), digest) == len(payload)
        assert (root/'valid').read_bytes() == payload
        for number, (raw, code, encoding, expected) in enumerate([
                (payload[:-1], 200, 'identity', digest), (payload+b'x', 200, 'identity', digest),
                (b'x'+payload[1:], 200, 'identity', digest), (payload, 200, 'identity', '0'*64),
                (payload, 206, 'identity', digest), (payload, 302, 'identity', digest),
                (payload, 200, 'gzip', digest)]):
            rejected(lambda: route.copy_response(response(raw, code, encoding), root/str(number), len(payload), expected))
            negative += 1
        rejected(lambda: route.copy_response(response(payload), root/'valid', len(payload), digest)); negative += 1
    print(json.dumps({'positive_controls': 2, 'negative_controls': negative,
        'real_network_requests': False, 'real_teacher_payload_read': False, 'numeric_execution': False}))


if __name__ == '__main__':
    main()
