"""Constant-buffer remote SHA verifier; never stores incoming source bytes."""
import argparse
import hashlib
import json
import re
import sys


def verify_stream(stream, expected_bytes, expected_sha):
    if type(expected_bytes) is not int or expected_bytes < 0:
        raise ValueError('Explicit nonnegative integer byte count required')
    if not isinstance(expected_sha, str) or re.fullmatch('[0-9a-f]{64}', expected_sha) is None:
        raise ValueError('Exact lowercase SHA256 required')
    digest = hashlib.sha256()
    count = 0
    while True:
        block = stream.read(min(4 * 1024**2, expected_bytes - count + 1))
        if not block:
            break
        count += len(block)
        if count > expected_bytes:
            raise ValueError('Unexpected trailing source bytes')
        digest.update(block)
    if count != expected_bytes:
        raise ValueError('Truncated source stream')
    if digest.hexdigest() != expected_sha:
        raise ValueError('Source SHA differs from original registration')
    return {'bytes': count, 'sha256': digest.hexdigest(), 'exact_EOF': True,
            'source_payload_stored': False, 'model_or_oracle_executed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-bytes', type=int, required=True)
    parser.add_argument('--expected-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(verify_stream(sys.stdin.buffer, args.expected_bytes, args.expected_sha256)))
