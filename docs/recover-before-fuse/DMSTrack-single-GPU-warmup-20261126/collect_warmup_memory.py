"""Preserve a terminated warmup and apply the existing full output verifier.

This is an independent report reader. It never launches or retries production.
"""
import datetime
import hashlib
import json
import math
import pathlib
import sys
import traceback

from verify_DMSTrack_native_cost_phase import native_reference, verify_phase


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read_memory(path, expected_keys):
    """Require full ordered frame scopes; unavailable counters are not zero."""
    counts = {}
    previous_elapsed = -1.0
    peaks = {'RSS_bytes': None, 'PSS_bytes': None, 'cuda_allocated_bytes': None,
             'cuda_reserved_bytes': None}
    coverage = {name: set() for name in ('frame_before', 'tracking_core_before',
                                       'tracking_core_after', 'frame_after')}
    order = ('frame_before', 'tracking_core_before', 'tracking_core_after', 'frame_after')
    active_key = None
    next_phase = 0
    records = 0

    def update(name, value):
        if type(value) is not int or value < 0:
            raise ValueError('unavailable or invalid memory counter: ' + name)
        peaks[name] = value if peaks[name] is None else max(peaks[name], value)

    with pathlib.Path(path).open() as handle:
        for ordinal, line in enumerate(handle):
            row = json.loads(line)
            elapsed = row['elapsed_seconds']
            if (type(row['sample']) is not int or row['sample'] != ordinal or
                    type(elapsed) not in (int, float) or not math.isfinite(elapsed) or
                    elapsed < 0 or elapsed < previous_elapsed):
                raise ValueError('memory sample ordering differs')
            previous_elapsed = elapsed
            phase = row['phase']
            if phase.endswith('_exception'):
                raise ValueError('failed memory observation scope')
            counts[phase] = counts.get(phase, 0) + 1
            update('RSS_bytes', row['process_status'].get('VmRSS'))
            update('PSS_bytes', row['process_smaps_rollup'].get('Pss'))
            cuda = row.get('cuda_allocator')
            if cuda is not None:
                update('cuda_allocated_bytes', cuda.get('allocated_bytes'))
                update('cuda_reserved_bytes', cuda.get('reserved_bytes'))
            if phase in coverage:
                identity = row['frame']
                if (type(identity) is not dict or type(identity.get('sequence')) is not str or
                        type(identity.get('frame')) is not int):
                    raise ValueError('invalid memory frame identity')
                key = (identity['sequence'], identity['frame'])
                if key not in expected_keys or key in coverage[phase]:
                    raise ValueError('unknown or repeated memory frame')
                if phase != order[next_phase] or (active_key is not None and key != active_key):
                    raise ValueError('memory frame scopes reordered or mismatched')
                if cuda is None:
                    raise ValueError('CUDA counters unavailable during native frame')
                active_key = key
                coverage[phase].add(key)
                next_phase = (next_phase + 1) % len(order)
                if next_phase == 0:
                    active_key = None
            if phase == 'observer_exit' and any((row.get('detail') or {}).get(k)
                    for k in ('native_exception', 'sampler_error')):
                raise ValueError('observer terminal contains failure')
            records += 1
    if active_key is not None or any(keys != expected_keys for keys in coverage.values()):
        raise ValueError('incomplete memory frame coverage')
    expected = {'observer_start': 1, 'observer_exit': 1, 'runtime_import_before': 1,
                'runtime_import_after': 1, 'checkpoint_deserialization_before': 2,
                'checkpoint_deserialization_after': 2,
                'original_weight_tensor_verification_before': 2,
                'original_weight_tensor_verification_after': 2}
    if any(counts.get(k) != v for k, v in expected.items()):
        raise ValueError('full native diagnostic phase coverage missing')
    if any(value is None for value in peaks.values()):
        raise ValueError('memory peak evidence unavailable')
    return {'memory_samples': records, 'phase_counts': counts,
            'sampled_process_and_allocator_peaks': peaks,
            'memory_frame_keys_exact_complete_no_duplicates': True}


def main(specification_path):
    if sys.platform != 'linux':
        raise RuntimeError('remote Linux required')
    spec = json.loads(pathlib.Path(specification_path).read_text())
    out = pathlib.Path(spec['collection_output']);out.mkdir()
    phase = pathlib.Path(spec['output'])
    result = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'automatic_retry': False, 'formal_cost_accepted': False,
              'same_resource_accepted': False, 'artifacts': []}
    try:
        terminal_path = pathlib.Path(spec['host_terminal'])
        if sha(terminal_path) != spec['host_terminal_sha256']:
            raise ValueError('host terminal changed')
        terminal = json.loads(terminal_path.read_text())
        if terminal['process_exited'] is not True:
            raise ValueError('live task cannot be collected')
        for path in sorted(phase.rglob('*')):
            if path.is_symlink():
                raise ValueError('output symlink forbidden')
            if path.is_file():
                before = path.stat()
                digest = sha(path)
                after = path.stat()
                if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                    raise ValueError('output changed during full readback')
                result['artifacts'].append({'path': path.relative_to(phase).as_posix(),
                                            'bytes': before.st_size, 'sha256': digest})
        (out / 'all-output-file-sha256.json').write_text(json.dumps(result['artifacts'], indent=2))
        if terminal['exit_code'] != 0:
            result['status'] = 'failed_execution_fully_preserved_no_retry'
            return 1
        for source in spec['frozen_source_files']:
            if sha(pathlib.Path(source['path'])) != source['sha256']:
                raise ValueError('frozen independent reader source changed')
        reference_path = pathlib.Path(spec['reference_manifest'])
        if sha(reference_path) != spec['reference_manifest_sha256']:
            raise ValueError('original reference manifest changed')
        reference = json.loads(reference_path.read_text())
        checked = verify_phase(phase, phase / spec['native_relative_path'], reference)
        (out / 'original-full-native-output-independent-readback.json').write_text(json.dumps(checked, indent=2))
        _, expected_keys = native_reference(reference)
        result.update(read_memory(phase / 'memory-observations.jsonl', expected_keys))
        result.update(status='warmup_scientific_output_parity_and_memory_readback_passed',
                      frames=1993, sequences=9,
                      GPU_allocator_not_total_physical_GPU_residency=True,
                      original_two_weights_and_1993_frame_output_standard_unchanged=True)
    except BaseException as error:
        result.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error))
        (out / 'failure.txt').write_text(traceback.format_exc())
    finally:
        result['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (out / 'result.json').write_text(json.dumps(result, indent=2))
        (out / 'result.sha256').write_text(sha(out / 'result.json') + '\n')
    return 0 if result['status'] == 'warmup_scientific_output_parity_and_memory_readback_passed' else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
