"""One transport-only check of four previously verified 8MiB original ranges."""
from pathlib import Path
import concurrent.futures
import datetime
import hashlib
import importlib.util
import json
import shlex
import subprocess
import time

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = BASE / 'teacher1337-xz6-four-lane-32MiB-qualification-20261028T0438'
ROOT = '/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225/selected0084'
ENTRY_SHA = '73b502581b1a64cd905c60463bdc1f9f8e31b21bdadf438f5e928b111b159745'


def main():
    entry = P / 'parallel_original_selected_readback_xz6_candidate.py'
    assert hashlib.sha256(entry.read_bytes()).hexdigest() == ENTRY_SHA
    checks = json.loads((P/'xz6-selected-readback-integrity-checks-20261028.json').read_bytes())
    assert checks['checks_passed'] == 13 and checks['entry_sha256'] == ENTRY_SHA
    spec = importlib.util.spec_from_file_location('xz6_original_range_control', entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = json.loads((BASE/'teacher1337-source-transfer-four-lane-control-20261028T0309/terminal-comparison.json').read_bytes())
    pins = original['results'][0]['streams'][0]['remote']['ranges']
    identity = original['results'][0]['streams'][0]['remote']['source_identity_before_after']
    assert len(pins) == 4 and sum(p['bytes'] for p in pins) == 33554432
    assert original['all_plaintext_bytes_equal_SHA']
    assert not OUT.exists()
    OUT.mkdir()
    fragments = OUT/'fragments'
    fragments.mkdir()
    start = time.monotonic()

    def worker(lane, pin):
        row = {'name': 'sequence-0.sqlite', 'offset': pin['offset'],
               'bytes': pin['bytes'], 'source_bytes': identity[2]}
        errors = OUT / ('lane-'+str(lane)+'.stderr.jsonl')
        with errors.open('xb') as log:
            child = subprocess.Popen([
                'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                'lbin@10.100.35.112', 'python3 -c '+shlex.quote(module.REMOTE)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
            child.stdin.write(json.dumps({'root': ROOT, 'ranges': [row]}).encode())
            child.stdin.close()
            try:
                reader = module.StrictSingleXZReader(child.stdout, pin['bytes'])
                rows = module.consume(reader, [row], fragments, lane)
                encoding = reader.complete_encoding_proof()
            finally:
                child.stdout.close()
            code = child.wait()
        assert code == 0, 'Retain failed control; no retry'
        remote = [json.loads(line) for line in errors.read_text().splitlines() if line.startswith('{')]
        assert len(remote) == 1
        module.check_remote(rows, remote[0])
        assert rows[0]['sha256'] == pin['sha256']
        assert remote[0]['source_identities'] == {'sequence-0.sqlite': identity}
        assert all(encoding[k] == remote[0]['compressed_transport'][k]
                   for k in ('encoded_bytes', 'encoded_sha256', 'decoded_bytes'))
        return {'lane': lane, 'SSH_observed_exit_code': code,
                'original_range': pin, 'row': rows[0], 'encoding_proof': encoding,
                'source_identity_matches_prior_verified_control': True}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda pair: worker(*pair), enumerate(pins)))
    combined = hashlib.sha256()
    for result in results:
        path = Path(result['row']['path'])
        assert path.stat().st_size == result['original_range']['bytes']
        assert module.digest(path) == result['original_range']['sha256']
        combined.update(path.read_bytes())
    assert combined.hexdigest() == '3c69244e187ffa539e061c07dde09dc039b570e6f37c80cdcbcf36d8fe95124a'
    encoded = sum(r['encoding_proof']['encoded_bytes'] for r in results)
    proof = {'at': datetime.datetime.now().astimezone().isoformat(),
             'candidate_sha256': ENTRY_SHA, 'results': results,
             'raw_bytes': 33554432, 'encoded_payload_bytes': encoded,
             'encoded_over_raw_ratio': encoded/33554432,
             'wall_seconds_under_existing_concurrent_load': time.monotonic()-start,
             'combined_original_plaintext_SHA': combined.hexdigest(),
             'all_four_actual_SSH_exit_codes': [r['SSH_observed_exit_code'] for r in results],
             'existing_transfers_untouched': True, 'source_modified': False,
             'new_dependency_installed': False, 'resource_caps_added': False,
             'numerical_execution': False, 'full_file_throughput_proven': False,
             'formal_same_resource_I': False, 'automatic_retry': False}
    with (OUT/'terminal-qualification.json').open('x') as stream:
        json.dump(proof, stream, indent=2)
        stream.write('\n')
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
