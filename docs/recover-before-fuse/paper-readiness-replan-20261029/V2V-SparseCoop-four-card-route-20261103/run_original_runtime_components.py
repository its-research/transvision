"""Original-runtime software components only; never a model qualification.

Requires a separately restored, admitted environment. No restoration, HTTP,
ClearML, model inputs, GPU kernels, resource caps, deletion, or automatic retry.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

PINS = {
    'logical_count_table.py': '59da52963591799845a27b6c99c91248a5c28279dd1e8ea38195ca5ce4323317',
    'check_logical_count_table.py': '7ff9252070fcc93e30d695affa8e2ff18294bfe22712bfcfd9bb7ed4e450225b',
    'logical_state_bank.py': '8d21522ab34cda4887d81eba8484f089c1dc847fa2c4f9840f8c5f54c0809e04',
    'check_torch_logical_state_bank.py': '51d09af11b8b512198dea902696c310c56053de2266f8a30bbf10eacd424aa8e',
    'logical_loader_pair.py': '9f06bb8d4805742ab1dd0a6660429d6834062133d5545a4996c310558055b255',
    'check_logical_loader_pair.py': 'c6138ae9d5f9a01c4b044c693d18715238c0b0c9474fcc9b1186b9df4f785559',
}


def check_sources(root):
    observed = {}
    for name, expected in PINS.items():
        path = root/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('ordinary pinned source required: '+name)
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError('component source mismatch: '+name)
        observed[name] = dict(bytes=len(raw), sha256=actual)
    return observed


def main():
    if platform.system() != 'Linux' or sys.flags.optimize:
        raise ValueError('Linux unoptimized interpreter only; no Mac execution')
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()  # Refuse reuse of any earlier attempt.
    root = args.sources.resolve(strict=True)
    output = args.output.resolve(strict=True)
    started = time.monotonic()
    result = dict(started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  scope='original-runtime CPU software components only',
                  passed=False, actual_model_or_dataset_executed=False,
                  actual_four_gpu_execution_qualified=False,
                  actual_SparseCoop_model_step_qualified=False,
                  complete_training_admitted=False, automatic_retry=False,
                  new_resource_caps=False, CUDA_globally_disabled=False,
                  stages=[])
    try:
        result['sources_before'] = check_sources(root)
        result['python'] = platform.python_version()
        result['executable'] = sys.executable
        if result['python'] != '3.8.20' or sys.executable != '/work/native-py38-venv/bin/python':
            raise ValueError('original interpreter identity required')
        import torch
        result['torch'] = str(torch.__version__)
        result['torch_cuda'] = torch.version.cuda
        if result['torch'] != '1.13.0+cu116' or result['torch_cuda'] != '11.6':
            raise ValueError('original PyTorch/CUDA build identity required')
        # No CUDA availability check or device operation is needed for these
        # CPU toy controls. Physical GPU admission remains a separate gate.
        commands = [
            ('logical_counts', [str(root/'check_logical_count_table.py'), str(output/'counts.json')]),
            ('logical_state', [str(root/'check_torch_logical_state_bank.py'), str(output/'state.json')]),
            ('loader_wiring', [str(root/'check_logical_loader_pair.py')]),
        ]
        for name, command in commands:
            row = dict(name=name, started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
            result['stages'].append(row)
            before = time.monotonic()
            with (output/(name+'.stdout')).open('xb') as stdout, (output/(name+'.stderr')).open('xb') as stderr:
                child = subprocess.run([sys.executable, '-B', *command], cwd=output,
                                       stdout=stdout, stderr=stderr, check=False)
            row.update(exit_code=child.returncode, wall_seconds=time.monotonic()-before)
            if child.returncode != 0:
                raise RuntimeError('component failed without retry: '+name)
        counts = json.loads((output/'counts.json').read_bytes())
        state = json.loads((output/'state.json').read_bytes())
        loader = json.loads((output/'logical-loader-wiring-controls.json').read_bytes())
        if counts['all_controls_passed'] is not True or state['all_software_controls_passed'] is not True:
            raise ValueError('component completion missing')
        if state['torch_version'] != result['torch'] or loader['logical_loaders'] != 8:
            raise ValueError('child runtime or logical layout mismatch')
        result['sources_after'] = check_sources(root)
        if result['sources_before'] != result['sources_after']:
            raise ValueError('source changed during component controls')
        result['passed'] = True
    except BaseException as exc:
        result.update(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    finally:
        result.update(finished_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      wall_seconds=time.monotonic()-started)
        result['saved_outputs'] = {}
        for path in sorted(output.iterdir()):
            if path.is_file() and not path.is_symlink():
                raw = path.read_bytes()
                result['saved_outputs'][path.name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        with (output/'runtime-components-result.json').open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps(dict(passed=result['passed'], output=str(output),
                              actual_SparseCoop_model_step_qualified=False)), flush=True)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
