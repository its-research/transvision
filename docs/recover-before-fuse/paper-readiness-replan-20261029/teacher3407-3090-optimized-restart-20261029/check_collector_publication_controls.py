"""Offline rejection checks; never runs numeric kernels or contacts ClearML."""
from pathlib import Path
import argparse
import copy
import hashlib
import io
import json
import tarfile
import collect_optimized_remaining45 as collector
import publish_optimized_overlay_once as publisher

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    checks = []
    def rejects(name, operation):
        try:
            operation()
        except (AssertionError, KeyError):
            checks.append(name)
        else:
            raise AssertionError('Unexpected acceptance: ' + name)
    data = json.loads((HERE / 'entry/candidate-input-manifest.json').read_bytes())
    ids = sorted(r['sequence_id'] for r in data['rows'] if r['sequence_id'] != '0087')
    release = dict(candidate_manifest=dict(sha256=collector.sha(HERE / 'entry/candidate-input-manifest.json')),
                   optimized_overlay=dict(sha256='b' * 64))
    orchestration = dict(errors=[], failures=[], completed_report_count=45, unlaunched=[],
                         results=[dict(sequence_id=sid) for sid in ids])
    contract = dict(task_id='a' * 32, input_manifest_sha256=release['candidate_manifest']['sha256'],
                    candidate_overlay_SHA='b' * 64, expected_sequences=ids, new_report_count=45,
                    reused_sequence='0087', reused_report_SHA=collector.PILOT_SHA,
                    reused_report_manifest_SHA='22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9',
                    report_headers_rewritten=False, parallel_sequences=8,
                    source_aware_full46_join_still_required=True, full46_accepted=False,
                    priority_training_admitted=False)
    admission = dict(resource_admission_passed=True, input_manifest_sha256=release['candidate_manifest']['sha256'],
                     CUDA_disabled=True, parallel_sequences=8)
    def validate(o=orchestration, c=contract, a=admission):
        return collector.validate_execution(data, o, c, a, 'a' * 32, release)
    assert validate() == ids
    checks.append('complete45_terminal_contract_schema')
    for key, value in [('completed_report_count', 44), ('errors', ['failed']), ('failures', ['failed']),
                       ('unlaunched', [ids[-1]]), ('results', orchestration['results'][:-1] + orchestration['results'][:1])]:
        o = copy.deepcopy(orchestration); o[key] = value
        rejects('reject_orchestration_' + key, lambda o=o: validate(o=o))
    for key, value in [('candidate_overlay_SHA', 'c' * 64), ('input_manifest_sha256', 'd' * 64),
                       ('reused_report_SHA', 'e' * 64), ('report_headers_rewritten', True),
                       ('parallel_sequences', 4), ('full46_accepted', True), ('priority_training_admitted', True)]:
        c = copy.deepcopy(contract); c[key] = value
        rejects('reject_contract_' + key, lambda c=c: validate(c=c))
    a = copy.deepcopy(admission); a['CUDA_disabled'] = False
    rejects('reject_GPU_enabled_admission', lambda: validate(a=a))
    archive = args.output / 'test-only-package.tar'
    body = b'original bytes\n'
    with tarfile.open(archive, 'w') as tf:
        info = tarfile.TarInfo('entry.py'); info.size = len(body)
        tf.addfile(info, io.BytesIO(body))
    spec = dict(bytes=archive.stat().st_size, sha256=publisher.sha(archive),
                members={'entry.py': dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())})
    publisher.validate_archive(archive, spec)
    checks.append('full_package_member_bytes_readback')
    for key, value in [('bytes', spec['bytes'] + 1), ('sha256', '0' * 64)]:
        bad = copy.deepcopy(spec); bad[key] = value
        rejects('reject_package_' + key, lambda bad=bad: publisher.validate_archive(archive, bad))
    bad = copy.deepcopy(spec); bad['members']['entry.py']['sha256'] = '0' * 64
    rejects('reject_member_tamper', lambda: publisher.validate_archive(archive, bad))
    result = dict(passed=True, checks=checks, count=len(checks), numeric_executed=False,
                   remote_contacted=False, inputs_are_test_fixtures=True,
                   sources={name: collector.sha(HERE / name) for name in
                            ('collect_optimized_remaining45.py', 'publish_optimized_overlay_once.py')})
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
