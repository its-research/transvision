"""Candidate authenticated transport, preserving registered compressed-byte identity."""
import json
from pathlib import Path
from urllib.parse import urlsplit
from stream_archive import extract_verified


def read_rank(task, key, destination, *, max_unpacked_bytes, max_members):
    import requests
    from clearml.backend_api.session import Session
    artifact = task.artifacts[key]
    url = urlsplit(artifact.url)
    if (url.scheme != 'http' or url.netloc not in
            ('10.100.34.118:8081', '10.100.35.118:8081') or
            url.username or url.password):
        raise ValueError('unapproved registered artifact origin')
    destination = Path(destination)
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError('preserve previous collection or partial extraction')
    with requests.get(artifact.url, headers={'Authorization': 'Bearer ' + Session().token},
                      stream=True, timeout=(10, 120), allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError('registered artifact response must be HTTP 200')
        if response.headers.get('Content-Encoding', 'identity') != 'identity':
            raise ValueError('HTTP content encoding would change byte identity')
        proof = extract_verified(response.raw, partial, expected_bytes=artifact.size,
                                 expected_sha256=artifact.hash,
                                 max_unpacked_bytes=max_unpacked_bytes,
                                 max_members=max_members)
    with (partial / 'archive-byte-binding.json').open('x') as stream:
        json.dump(proof, stream, sort_keys=True)
    partial.rename(destination)
    return {'sha256': artifact.hash, 'bytes': artifact.size}
