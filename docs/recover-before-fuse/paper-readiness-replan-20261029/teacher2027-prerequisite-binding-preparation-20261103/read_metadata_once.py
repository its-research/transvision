"""Linux-only, specifically authorized metadata acquisition; never teacher admission.

Input comes from a fresh read-only SDK registration observation. Credentials stay
in stdin. Reuse the original archive member verifier without editing its body.
No databases, models, numeric oracles, task mutations, deletion, or retries.
"""
import base64
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import sys
import urllib.request

SOURCE = 'abaf7070a8ac4a5597dfedf88f7c8806'
ORIGIN = 'http://10.100.34.118:8081/'
ROOT = Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher2027-mainforest-metadata-source-readback-once-20261103')
JOB = Path('/home/lbin/rbf-mainforest-reference-alias-package-preparation-20261102/job')
HELPER_SHA = 'e95fb32715801ecc0acea749b40abc461cc7e53d23491ff009d8033a8539e7fd'
OLD_SHA = '979dd0ea38489215b487297ae554b1bdf6147543c51e1c98c29447f921660e53'
SPECS = {
    'attempt-preservation': (7311360, 'db4415e6a75a90157d571eb68c58b7d75ce144c9a1d9e380c20b4ef7e6e1610e'),
    'attempt-preservation-readback': (108262, 'b36fc4c5d4cc4e590b5c920f366fddf7610d9ac0f016c2c4eb00009eccca8de5'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink')


def validate(request):
    grant = request['authorization']
    require(grant['approved'] is True and grant['scope'] == 'teacher2027_metadata_source_readback_once', 'specific grant required')
    require(grant['maximum_attempts'] == 1 and type(grant['maximum_attempts']) is int, 'one attempt')
    require(grant['automatic_retry'] is False, 'no retry')
    require(grant['source_task'] == request['source_task'] == SOURCE, 'source Task')
    require(request['source_status'] == 'completed', 'completed source')
    require(set(request['artifacts']) == set(SPECS), 'exact two artifacts')
    require(set(request['headers']) <= {'Authorization', 'Accept-Encoding'}, 'unexpected headers')
    for name, (size, digest) in SPECS.items():
        row = request['artifacts'][name]
        require(type(row['bytes']) is int and row['bytes'] == size and row['sha256'] == digest, 'artifact identity')
        require(row['url'].startswith(ORIGIN) and '\n' not in row['url'] and '\r' not in row['url'], 'fixed origin')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def download(row, path, headers):
    h = hashlib.sha256()
    count = 0
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(urllib.request.Request(row['url'], headers=headers), timeout=120) as response:
        require(response.status == 200 and response.geturl() == row['url'], 'no redirects')
        require(response.headers.get('Content-Encoding', 'identity') == 'identity', 'no decoding')
        with path.open('xb') as stream:
            while block := response.read(1024**2):
                count += len(block)
                require(count <= row['bytes'], 'oversized payload')
                stream.write(block)
                h.update(block)
    require(count == row['bytes'] and h.hexdigest() == row['sha256'], 'full SHA/EOF')


def main(request):
    require(platform.system() == 'Linux', 'no Mac computation')
    validate(request)
    helper = Path(__file__).with_name('verify_registered_attempt_archive.py')
    ordinary(helper)
    require(sha(helper) == HELPER_SHA, 'unchanged original helper')
    ordinary(ROOT)
    require(not ROOT.exists(), 'preserve previous attempt; no retry')
    require(shutil.disk_usage(ROOT.parent).free > sum(s[0] for s in SPECS.values()) + 5*1024**3, 'original collector free reserve')
    ROOT.mkdir(mode=0o700)
    result = dict(source_task=SOURCE, at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  automatic_retry=False, teacher_prerequisite_qualified=False,
                  teacher_task_created=False, numeric_or_model_executed=False)
    try:
        for name, row in request['artifacts'].items():
            download(row, ROOT/name, request['headers'])
        index = json.loads((ROOT/'attempt-preservation-readback').read_bytes())
        spec = importlib.util.spec_from_file_location('unchanged_member_verifier', helper)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        proof = module.verify_archive(ROOT/'attempt-preservation', index, ROOT/'metadata',
                                      registered_sha256=SPECS['attempt-preservation'][1],
                                      registered_bytes=SPECS['attempt-preservation'][0])
        old = JOB/'reuse/rank0-verification.json'
        ordinary(old)
        require(sha(old) == OLD_SHA, 'original six-sequence receipt')
        records = []
        for rank in range(8):
            path = old if rank == 0 else ROOT/'metadata/ranks'/('rank'+str(rank))/'verification.json'
            report = json.loads(path.read_bytes())['verification']
            require(report['rank'] == rank and report['world_size'] == 8, 'rank binding')
            for seq in report['sequences']:
                records.append(dict(sequence_id=seq['sequence_id'], database_sha256=seq['database_sha256'],
                                    rank=rank, report_sha256=sha(path),
                                    semantic_mode='five_frozen' if rank == 0 else 'four_frozen_plus_independently_paired_optimized_fresh'))
        require(len(records) == len({r['sequence_id'] for r in records}) == 46, '46 unique sequence proofs')
        result.update(metadata_readback=proof, sequences=sorted(records, key=lambda r:r['sequence_id']),
                      source_metadata_acquired=True,
                      source_metadata_only_not_semantic_or_teacher_reacceptance=True)
    except BaseException as error:
        result.update(failed=True, error_type=type(error).__name__)
        raise
    finally:
        with (ROOT/'result.json').open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    saved = ROOT/'result.json'
    print(json.dumps(dict(result_base64=base64.b64encode(saved.read_bytes()).decode(),
                          sha256=sha(saved))))


if __name__ == '__main__':
    main(json.load(sys.stdin))
