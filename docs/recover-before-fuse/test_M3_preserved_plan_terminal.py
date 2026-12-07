"""Exercise the terminal verifier with copied original streams and fake records.

This is not a new producer run or scientific acceptance. Originals are read-only.
"""
import copy
import json
from pathlib import Path
import shutil
import tempfile

import run_M3_2027_preserved_plan_candidate as producer
import verify_M3_2027_preserved_plan_candidate as verifier


def exercise(original):
    rejected = []
    with tempfile.TemporaryDirectory(prefix='rbf-M3-terminal-test-') as directory:
        root = Path(directory) / 'synthetic-attempt'
        run = root / producer.TARGET['run_id']
        run.mkdir(parents=True)
        for name in verifier.EXPECTED:
            shutil.copyfile(original / producer.TARGET['run_id'] / name, run / name)
        shutil.copyfile(original / 'frozen-plan.json', root / 'frozen-plan.json')
        receipt = json.loads((original / producer.TARGET['run_id'] / 'receipt.json').read_text())
        summary = {'status': 'completed', 'plan_sha256': producer.PLAN_SHA,
                   'runs': {producer.TARGET['run_id']: receipt}}
        attempt = {'target': producer.TARGET, 'original_entry_sha256': producer.ENTRY_SHA,
                   'registered_plan_sha256': producer.PLAN_SHA,
                   'wrapper_sha256': verifier.sha(Path(producer.__file__))}
        manifest = root.with_name(root.name + '-attempt.json')
        runtime_path = root.with_name(root.name + '-runtime.json')

        def write(path, value):
            path.write_text(json.dumps(value))

        write(manifest, attempt)
        runtime = {'attempt_sha256': verifier.sha(manifest),
                   'observed_at': 'synthetic-fixture-only', 'numpy_version': 'fixture',
                   'torch_version': 'fixture', 'numpy_CPU_features': {'AVX2': True},
                   'CUDA_initialized': False}
        write(runtime_path, runtime)
        write(root / 'summary.json', summary)
        write(run / 'receipt.json', receipt)
        assert verifier.verify(root)['strict_original_stream_bytes_equal']

        cases = []
        changed = copy.deepcopy(summary)
        changed['status'] = 'in_progress'
        cases.append(('in_progress', root / 'summary.json', changed))
        changed = copy.deepcopy(summary)
        changed['runs'][producer.TARGET['run_id']]['frames'] -= 1
        cases.append(('unbound_receipt', root / 'summary.json', changed))
        cases.append(('wrapper_mismatch', manifest, dict(attempt, wrapper_sha256='0' * 64)))
        cases.append(('runtime_attempt_mismatch', runtime_path,
                      dict(runtime, attempt_sha256='0' * 64)))
        cases.append(('missing_runtime_version', runtime_path, dict(runtime, numpy_version='')))
        for name, path, value in cases:
            saved = path.read_bytes()
            write(path, value)
            try:
                try:
                    verifier.verify(root)
                except ValueError:
                    rejected.append(name)
                else:
                    raise AssertionError('accepted ' + name)
            finally:
                path.write_bytes(saved)
        failure = root / 'failure.json'
        failure.write_text('{}')
        try:
            verifier.verify(root)
        except ValueError:
            rejected.append('failure_marker')
        else:
            raise AssertionError('accepted failed attempt')
        failure.unlink()
        # Mutate only the private copy, never a hard link to preserved evidence.
        with (run / 'predictions.jsonl').open('ab') as stream:
            stream.write(b'corruption-fixture')
        try:
            verifier.verify(root)
        except ValueError:
            rejected.append('stream_corruption')
        else:
            raise AssertionError('accepted corrupt stream')
    return rejected


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({'rejected': exercise(args.original),
                      'synthetic_terminal_records': True, 'new_scientific_acceptance': False}))
