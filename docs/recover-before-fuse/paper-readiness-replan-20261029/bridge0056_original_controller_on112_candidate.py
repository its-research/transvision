"""UNTESTED Linux bridge. Preserve the pinned original REMOTE and its gates.

Preparation is not authorization. Never execute this bridge on Mac. New source
staging and qualification require the existing explicit authorization process.
"""
import argparse
import ast
import datetime
import hashlib
import io
import json
from pathlib import Path
import sys

CONTROLLER_SHA = '9bcd6dae2d7b4941680434088a2178bd229fb1ed3e3ef1433b4a26230302080c'
MANIFEST_SHA = 'be3406083da21faf5c4c1e9e05e52c3fb461f75608839618d3c7c50c95a7099a'
NUMERIC_CONTAINER = '7d44091db94f045d30f88eaf9cbb92df396f12b5ac469199c1e28558e2865c9c'
ROOT = '/home/lbin/rbf-original1337-first0056-cache-numeric-20261030'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def original_parts(raw):
    assert digest(raw) == CONTROLLER_SHA, 'original controller source changed'
    tree = ast.parse(raw)
    remote = [n for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'REMOTE' for t in n.targets)]
    validators = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'validate_authorization']
    assert len(remote) == len(validators) == 1
    body = ast.literal_eval(remote[0].value)
    assert isinstance(body, str)
    namespace = {}
    module = ast.Module(body=validators, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), '<original-authorization>', 'exec'), namespace)
    return body, namespace['validate_authorization']


def predecessor(receipt_path, receipt_sha, source_path, source_sha):
    receipt_raw = receipt_path.read_bytes()
    source_raw = source_path.read_bytes()
    assert digest(receipt_raw) == receipt_sha
    assert digest(source_raw) == source_sha
    r, s = json.loads(receipt_raw), json.loads(source_raw)
    assert r['sequence'] == s['sequence'] == '0072'
    assert r['seed'] == 1337 and r['events'] == 143 and r['factor_rows'] == 6397
    assert r['actual_container_exit_code'] == r['actual_SSH_exit_code'] == 0
    for key in ('all_small_outputs_and_source_SHA_read_back',
                'source_gzip_full_SHA_reread_on112',
                'registered_original_archive_size_SHA_refreshed',
                'all7_original_source_members_current_SHA_reread',
                'original_six_numeric_oracles_passed', 'source_preserved'):
        assert r[key] is True
    assert r['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert r['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert s['all7_full_source_SHA_passed_on112'] is True
    assert len(s['files']) == 7
    assert s['successful_numeric_container_id'] == NUMERIC_CONTAINER
    assert s['Mac_computation'] is False and s['remote_payload_saved'] is False


class OriginalWireInput:
    """Replay one validated header, then the same untouched payload stream."""
    def __init__(self, header, payload):
        assert header.endswith(b'\n') and header.count(b'\n') == 1
        self.header = header
        self.payload = payload
        self.sent = False
        self.buffer = self

    def readline(self, *args):
        assert not self.sent, 'the original protocol has exactly one header'
        self.sent = True
        return self.header

    def read(self, size=-1):
        assert self.sent
        return self.payload.read(size)


def payload_for(mode, manifest_raw, authorization, validate):
    assert digest(manifest_raw) == MANIFEST_SHA
    manifest = json.loads(manifest_raw)
    assert manifest['sequence'] == '0056' and len(manifest['files']) == 19
    assert manifest['total_bytes'] == 547453592
    assert manifest['expected_decoded_scratch_bytes'] == 2152636416
    if mode != 'resources':
        validate(authorization, mode, MANIFEST_SHA, CONTROLLER_SHA)
    p = dict(root=ROOT, mode=mode, manifest_text=manifest_raw.decode(),
             manifest_SHA=MANIFEST_SHA, controller_SHA=CONTROLLER_SHA)
    if mode != 'resources':
        p['authorization'] = authorization
    return p


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare-wire', 'resources', 'stage', 'preflight', 'numeric'])
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--authorization-sha256', required=True)
    parser.add_argument('--predecessor-receipt', type=Path, required=True)
    parser.add_argument('--predecessor-receipt-sha256', required=True)
    parser.add_argument('--predecessor-source', type=Path, required=True)
    parser.add_argument('--predecessor-source-sha256', required=True)
    args = parser.parse_args()
    here = args.prepared.absolute()
    assert here.is_dir() and not any(p.is_symlink() for p in (here, *here.parents))
    controller_raw = (here / 'control_first0056_once.py').read_bytes()
    manifest_raw = (here / 'candidate-stage-manifest.json').read_bytes()
    remote, validate = original_parts(controller_raw)
    authorization_raw = args.authorization.read_bytes()
    assert digest(authorization_raw) == args.authorization_sha256
    authorization = json.loads(authorization_raw)
    predecessor(args.predecessor_receipt, args.predecessor_receipt_sha256,
                args.predecessor_source, args.predecessor_source_sha256)
    mode = 'stage' if args.mode == 'prepare-wire' else args.mode
    p = payload_for(mode, manifest_raw, authorization, validate)
    header = json.dumps(p).encode() + b'\n'
    if args.mode == 'prepare-wire':
        assert not Path(ROOT).exists(), 'inspect existing attempt; never replace it'
        with (here / 'stage-wire.json').open('xb') as out:
            out.write(header)
        proof = dict(at=datetime.datetime.now().astimezone().isoformat(),
                     controller_SHA=CONTROLLER_SHA, manifest_SHA=MANIFEST_SHA,
                     wire_SHA=digest(header), authorization_SHA=digest(authorization_raw),
                     predecessor_receipt_SHA=args.predecessor_receipt_sha256,
                     predecessor_source_SHA=args.predecessor_source_sha256,
                     stage_or_numeric_started=False, automatic_retry=False)
        with (here / 'wire-preparation-proof.json').open('x') as out:
            json.dump(proof, out, indent=2)
        print(json.dumps(proof))
        return
    incoming = sys.stdin.buffer
    if mode == 'stage':
        supplied = incoming.readline(1024 * 1024)
        assert supplied == header == (here / 'stage-wire.json').read_bytes()
    else:
        assert incoming.read(1) == b'', 'no payload allowed outside original stage'
    # No model/oracle code is replaced: this is the exact SHA-pinned REMOTE.
    # Its original resource checks, active-container allowlist, image checks,
    # stage SHA/EOF, preflight gates and one-shot markers execute unchanged.
    with (here / (mode + '-bridge-once.json')).open('x') as out:
        json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),
                       bridge_SHA=digest(Path(__file__).read_bytes()),
                       controller_SHA=CONTROLLER_SHA, manifest_SHA=MANIFEST_SHA,
                       automatic_retry=False), out, indent=2)
    old_stdin = sys.stdin
    try:
        sys.stdin = OriginalWireInput(header, incoming)
        exec(compile(remote, '<unchanged-original-0056-REMOTE>', 'exec'),
             {'__name__': '__original_remote__'})
    finally:
        sys.stdin = old_stdin


if __name__ == '__main__':
    main()
