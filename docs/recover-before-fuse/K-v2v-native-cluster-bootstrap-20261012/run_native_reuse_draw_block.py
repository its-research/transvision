"""Evaluate a frozen draw range from one independently staged native cohort."""
import argparse
import json
from multiprocessing import get_context
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from materialize_native_cluster_draw import digest, materialize, verified_source
from native_bootstrap_draw_shards import execution_binding, read_block, sha, write_block
from native_draw_overlap_cache import NativeDrawOverlapCache
from native_score_history import NativeScoreHistory
import qualify_native_draw_metric_reuse as reference_evaluator
from run_native_cluster_bootstrap import read_bound, resource_receipt_binding
from tools.event_track_v2x.evaluate_v2v4real_native_vehicle import load_native


def formal_binding(job, runtime_sha256, manifest_record, admission_record):
    """Bind a formal block to its canonical registered archive and admission."""
    manifest = read_bound(manifest_record)
    resources = resource_receipt_binding(admission_record, manifest_record['sha256'])
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('formal bootstrap requires CUDA to be disabled before process start')
    jobs = [row for row in manifest['jobs'] if
            (row['canonical_method'],row['canonical_group']) ==
            (job['canonical_method'],job['canonical_group'])]
    if (len(jobs) != 1 or jobs[0] != job
            or manifest['frozen_draws_plan_sha256'] != job['shared_draw_plan_sha256']
            or manifest['native_runtime']['sha256'] != runtime_sha256):
        raise ValueError('native block job or runtime differs from the admitted canonical plan')
    return resources


def verified_draws(job, staged, plan_path):
    plan_path = Path(plan_path)
    hashes = job['native_input_hashes']
    if sha(json.dumps(hashes, sort_keys=True).encode()) != job['native_input_set_sha256']:
        raise ValueError('native input set binding differs')
    verified_source(Path(staged), hashes)
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if sha(plan_bytes) != job['shared_draw_plan_sha256']:
        raise ValueError('native draw plan bytes differ')
    draw_path = plan_path.with_name('shared-sequence-draws.npy')
    if digest(draw_path) != plan['files'][draw_path.name]:
        raise ValueError('native sequence draw bytes differ')
    draws = np.load(draw_path, allow_pickle=False)
    reference = np.random.Generator(np.random.PCG64(1337)).integers(0, 9, (10000, 9), dtype=np.int64)
    if draws.dtype != np.int64 or not np.array_equal(draws, reference):
        raise ValueError('expected the frozen 10,000 ordered sequence draws')
    return draws


def compare_reference(source, staged, hashes, orders, reports, first, timeout, on_progress=None):
    """Independently rerun each ordered draw through the fixed author evaluator."""
    compared = []
    with TemporaryDirectory(prefix='native-block-reference-') as temporary:
        directory = Path(temporary)
        for index, (order, candidate) in enumerate(zip(orders, reports, strict=True), first):
            work = directory / f'draw-{index}'
            staging = materialize(staged, work, order.tolist(), hashes)
            command = [sys.executable, reference_evaluator.__file__, str(source),
                       '--original', str(work)]
            subprocess.run(command, check=True, timeout=timeout)
            original = json.loads((work / 'original.json').read_bytes())
            if candidate != original:
                raise ValueError(f'native draw {index} differs from author thresholds, counts or metrics')
            compared.append({'draw_index': index, 'sequence_order': staging['indices'],
                             'threshold_rows': len(original['rows']) - 2,
                             'full_report_sha256': sha(json.dumps(original, sort_keys=True).encode())})
            print('NATIVE_REFERENCE_STEP', index + 1 - first, len(reports),
                  'draw_index', index, 'pid', os.getpid(), flush=True)
            if on_progress is not None:
                on_progress()
    return compared


def compute_block(job, source, staged, plan_path, runtime_sha256, start, stop, output,
                  *, reference_timeout=None, reuse_caches=False, max_match_states=None,
                  vectorized_overlap_accumulation=False, on_progress=None):
    """Reuse per-sequence matches within a block in a dedicated worker process."""
    source, staged, output = (Path(path).resolve() for path in (source, staged, output))
    if output.exists():
        raise FileExistsError(output)
    draws = verified_draws(job, staged, plan_path)
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(draws):
        raise ValueError('invalid native draw range')
    if reference_timeout is not None and reference_timeout <= 0:
        raise ValueError('positive author evaluator timeout required')
    binding = execution_binding(job, runtime_sha256)
    started = monotonic()

    def ordered_draws():
        for index in range(start, stop):
            yield draws[index].tolist()
            completed = index + 1 - start
            elapsed = monotonic() - started
            eta = elapsed * (stop - index - 1) / completed
            print('NATIVE_BOOTSTRAP_STEP', job['canonical_method'], job['canonical_group'],
                  completed, stop - start, 'draw_index', index, 'pid', os.getpid(),
                  'elapsed_seconds', round(elapsed, 3), 'compute_eta_seconds', round(eta, 3), flush=True)
            if on_progress is not None:
                on_progress()

    working_directory = Path.cwd()
    try:
        reports, states = reference_evaluator.candidates(
            load_native(source), staged, ordered_draws(),
            overlap_cache=NativeDrawOverlapCache if reuse_caches else None,
            score_history=NativeScoreHistory if reuse_caches else None,
            max_match_states=max_match_states,
            vectorized_overlap_accumulation=vectorized_overlap_accumulation)
    finally:
        os.chdir(working_directory)
    if len(reports) != stop - start or not states:
        raise ValueError('native evaluator returned incomplete draw results')
    proof = {'compute_elapsed_seconds':monotonic() - started}
    if reference_timeout is not None:
        reference_started = monotonic()
        proof['independent_reference'] = compare_reference(
            source, staged, job['native_input_hashes'], draws[start:stop],
            reports, start, reference_timeout, on_progress)
        proof['reference_elapsed_seconds'] = monotonic() - reference_started
    metrics = np.asarray([[float.fromhex(value) for value in report['metrics']]
                          for report in reports], dtype=np.float64)
    return {**write_block(output, draws, start, metrics, binding),
            'execution_binding': binding, 'sequence_states_computed': states,
            'reuse_caches': reuse_caches, 'max_match_states': max_match_states,
            'vectorized_overlap_accumulation': vectorized_overlap_accumulation, **proof}


def run_timed_block(output, timeout, evaluate, *, verify=None):
    """Stop an owned stalled process group and publish only a complete block."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    context = get_context('fork')
    with TemporaryDirectory(prefix='.native-block-', dir=output.parent) as scratch:
        read, write = context.Pipe(duplex=False)
        staged = Path(scratch) / output.name

        def run():
            read.close()
            os.setsid()
            with write:
                def completed():
                    write.send(monotonic())

                completed()
                write.send(evaluate(staged, completed))

        process = context.Process(target=run)
        process.start()
        write.close()
        deadline = monotonic() + timeout
        try:
            with read:
                while read.poll(max(0, deadline - monotonic())):
                    try:
                        received = read.recv()
                    except EOFError as error:
                        process.join(timeout=max(0, deadline - monotonic()))
                        raise RuntimeError(f'native block exited without a receipt ({process.exitcode})') from error
                    if isinstance(received, dict):
                        if monotonic() > deadline:
                            break
                        process.join(timeout=max(0, deadline - monotonic()))
                        if process.exitcode == 0:
                            if verify is not None:
                                verify(staged, received)
                            os.link(staged, output)
                            return dict(received, path=str(output))
                        if process.exitcode is not None:
                            raise RuntimeError(f'native block exited with status {process.exitcode}')
                        break
                    if received > deadline:
                        break
                    deadline = received + timeout
            raise TimeoutError('native draw or block finalization exceeded the admitted timeout')
        finally:
            if process.is_alive():
                try:
                    if os.getpgid(process.pid) == process.pid:
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                except ProcessLookupError:
                    pass
                process.join()
            process.close()



def execute_formal_block(job, source, staged, plan_path, runtime_sha256, start, stop, output,
                         manifest_record, admission_record, *, reference_timeout=None,
                         reuse_caches=False, max_match_states=None, vectorized_overlap_accumulation=False):
    formal = formal_binding(job, runtime_sha256, manifest_record, admission_record)
    timeout = formal['per_draw_timeout_seconds']
    draws = verified_draws(job, staged, plan_path)
    binding = execution_binding(job, runtime_sha256)
    author_timeout = min(reference_timeout, timeout) if reference_timeout is not None else None

    def evaluate(temporary, on_progress):
        return compute_block(job, source, staged, plan_path, runtime_sha256, start, stop,
                             temporary, reference_timeout=author_timeout, reuse_caches=reuse_caches,
                             max_match_states=max_match_states,
                             vectorized_overlap_accumulation=vectorized_overlap_accumulation,
                             on_progress=on_progress)

    def verify(temporary, receipt):
        if ((receipt['first_draw'], receipt['stop_draw']) != (start,stop)
                or receipt['execution_binding'] != binding):
            raise ValueError('completed block differs from its admitted range or execution')
        read_block(draws, dict(receipt, path=temporary), binding)

    receipt = run_timed_block(output, timeout, evaluate, verify=verify)
    receipt['formal_resource_binding'] = formal
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--staged', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--runtime-sha256', required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--stop', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-timeout', type=int,
                        help='compare every draw in the block with the author evaluator')
    parser.add_argument('--reuse-caches', action='store_true',
                        help='reuse 3D IoUs and repeated native score means')
    parser.add_argument('--max-match-states', type=int,
                        help='bound retained per-sequence match states within the block')
    parser.add_argument('--vectorized-overlap-accumulation', action='store_true',
                        help='apply ordered binary64 accumulation to cached overlap terms')
    parser.add_argument('--formal-manifest', nargs=2, metavar=('PATH','SHA256'))
    parser.add_argument('--resource-admission', nargs=2, metavar=('PATH','SHA256'))
    args = parser.parse_args()
    job = json.loads(args.job.read_bytes())
    if bool(args.formal_manifest) != bool(args.resource_admission):
        parser.error('formal execution requires both the manifest and the resource admission')
    arguments = (job, args.source, args.staged, args.plan, args.runtime_sha256,
                 args.start, args.stop, args.output)
    settings = dict(reference_timeout=args.reference_timeout, reuse_caches=args.reuse_caches,
                    max_match_states=args.max_match_states,
                    vectorized_overlap_accumulation=args.vectorized_overlap_accumulation)
    if args.formal_manifest:
        manifest = dict(zip(('path','sha256'),args.formal_manifest,strict=True))
        admission = dict(zip(('path','sha256'),args.resource_admission,strict=True))
        receipt = execute_formal_block(*arguments,manifest,admission,**settings)
    else:
        receipt = compute_block(*arguments,**settings)
    print(json.dumps(receipt, sort_keys=True), flush=True)
