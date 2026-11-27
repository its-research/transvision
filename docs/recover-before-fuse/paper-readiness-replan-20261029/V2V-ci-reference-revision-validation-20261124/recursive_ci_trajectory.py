"""Record every CI decision while replaying a complete isolated V2V sequence.

Both modes preserve the frozen return value on positive dimensions. The
reference mode classifies each call using an independent linear QR solve and
uses whitened QR for the logarithmic fallback. Runtime installation is private
to one child process. The frozen runtime files are never edited.
"""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import sys


BASE_DRIVER = 'da84ccee35834a660e29613fed011e8663763b728f0333431a03218814b384a5'
MANIFEST = 'dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
INVENTORY = '028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
PLAN = '49cc0fbb56649c3be797a59e07fcfa0af4a172329940aa1a64fd5d5599849ce5'
START = '  with torch.inference_mode():result=runtime(config).replay('
ATTACH = "  revision_install(a, u, root, out, [events[i]['event_id'] for i in selected], runtime(config))\n"


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build_driver(original):
    assert hashlib.sha256(original).hexdigest() == BASE_DRIVER
    text = original.decode()
    assert text.count(START) == 1 and text.count('revision_install') == 0
    code = text.replace(START, ATTACH + START)
    compile(code, 'isolated-recursive-ci-driver.py', 'exec')
    return code.encode()


def solver(path, name, expected, np):
    assert digest(path) == expected
    fn, = [f for f in ast.parse(path.read_bytes()).body if isinstance(f, ast.FunctionDef) and f.name == name]
    ns = {'np': np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
    return ns[name]


def linear_reference(np, x, A, y, B, w):
    # The caller has already aligned yaw. It wraps the output after fusion.
    identity = np.eye(9)
    left = np.sqrt(w) * np.linalg.solve(np.linalg.cholesky(A), identity)
    right = np.sqrt(1.0 - w) * np.linalg.solve(np.linalg.cholesky(B), identity)
    Q, R = np.linalg.qr(np.vstack((left, right)), mode='reduced')
    mean = np.linalg.solve(R, Q.T @ np.concatenate((left @ x, right @ y)))
    inverse = np.linalg.solve(R, identity)
    return mean, inverse @ inverse.T


def write_line(stream, doc):
    stream.write(json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')


class Recorder:
    def __init__(self, unit, mode, events, output, np, solver_fn, blas):
        assert unit in (34, 43) and mode in ('candidate', 'independent')
        assert len(events) == len(set(events)) == 221
        self.unit, self.mode, self.events, self.output = unit, mode, events, output
        self.np, self.solve, self.blas = np, solver_fn, blas
        self.completed = self.calls = self.triggers = 0
        self.event = None
        self.first_trigger = None
        self.progress = (output / 'ci-event-counts.jsonl').open('x')
        self.witnesses = gzip.open(output / 'ci-trigger-witnesses.jsonl.gz', 'xt', compresslevel=1)

    def install(self, tracking, fusion, stream_type):
        original = tracking.covariance_intersection
        assert original is fusion.covariance_intersection
        self.original = original
        self.result_type = fusion.CIFusion
        tracking.covariance_intersection = self.fuse
        step = stream_type.step
        record = self
        def traced_step(stream, deliveries, *, frame_id, reference_us, decision_us, event_id):
            assert record.event is None and event_id == record.events[record.completed]
            record.event = dict(ordinal=record.completed, event_id=event_id, ci_calls=0, trigger_calls=0)
            try:
                result = step(stream, deliveries, frame_id=frame_id, reference_us=reference_us,
                              decision_us=decision_us, event_id=event_id)
                audit = json.loads(result.tracking_audit_json)
                assert audit['event_id'] == event_id and not stream.tracker.db.in_transaction
                record.event.update(committed=True, state_updates=audit['state_updates'],
                                    prediction_sha256=hashlib.sha256(result.prediction_json).hexdigest(),
                                    audit_sha256=hashlib.sha256(result.tracking_audit_json).hexdigest())
                record.completed += 1
                return result
            except BaseException as exc:
                record.event.update(committed=False, error_type=type(exc).__name__, detail=str(exc))
                raise
            finally:
                write_line(record.progress, record.event)
                record.progress.flush()
                record.witnesses.flush()
                record.event = None
        stream_type.step = traced_step

    def fuse(self, x, A, y, B, *, weight_first):
        assert self.event is not None and weight_first == 0.5
        np = self.np
        frozen = self.original(x, A, y, B, weight_first=weight_first)
        assert frozen.mean.shape == (9,) and frozen.covariance.shape == (9, 9)
        assert np.isfinite(frozen.mean).all() and np.isfinite(frozen.covariance).all()
        self.calls += 1
        self.event['ci_calls'] += 1
        frozen_dims = frozen.mean[3:6]
        negative = frozen_dims <= 0
        if self.mode == 'independent':
            reference, cov = linear_reference(np, x, A, y, B, weight_first)
            if (not np.array_equal(negative, reference[3:6] <= 0) or
                    not np.allclose(frozen.mean, reference, atol=1e-8, rtol=1e-8) or
                    not np.allclose(frozen.covariance, cov, atol=1e-8, rtol=1e-8)):
                raise ArithmeticError(f"Frozen and linear QR disagree for event {self.event['event_id']} CI call {self.event['ci_calls']}")
            negative = reference[3:6] <= 0
        if not np.any(negative):
            return frozen
        assert np.all(x[3:6] > 0) and np.all(y[3:6] > 0)
        m, S = self.solve(x, A, y, B, weight_first)
        assert m.shape == (9,) and S.shape == (9, 9)
        assert np.isfinite(m).all() and np.isfinite(S).all() and np.all(m[3:6] > 0)
        np.testing.assert_allclose(S, S.T, atol=1e-8, rtol=1e-8)
        np.linalg.cholesky(S)
        self.event['trigger_calls'] += 1
        self.triggers += 1
        if self.first_trigger is None:
            self.first_trigger = dict(ordinal=self.completed, event_id=self.event['event_id'], ci_call=self.event['ci_calls'])
        write_line(self.witnesses, dict(event_id=self.event['event_id'], ordinal=self.completed,
                   ci_call=self.event['ci_calls'], weight=weight_first,
                   left_mean=x.tolist(), left_covariance=A.tolist(), right_mean=y.tolist(), right_covariance=B.tolist(),
                   frozen_mean=frozen.mean.tolist(), frozen_covariance=frozen.covariance.tolist(),
                   corrected_mean=m.tolist(), corrected_covariance=S.tolist()))
        return self.result_type(m, S, weight_first)

    def finish(self, success):
        self.progress.close()
        self.witnesses.close()
        summary = dict(unit=self.unit, mode=self.mode, first_event=self.events[0], last_planned=self.events[-1],
                       planned_events=len(self.events), committed_events=self.completed, ci_calls=self.calls,
                       trigger_calls=self.triggers, first_trigger=self.first_trigger, full_replay_finished=bool(success),
                       event_counts_sha256=digest(self.output / 'ci-event-counts.jsonl'),
                       witnesses_sha256=digest(self.output / 'ci-trigger-witnesses.jsonl.gz'), blas=self.blas,
                       full_unit_acceptance=False, all81_consistency_proven=False)
        with (self.output / 'ci-trajectory-summary.json').open('x') as stream:
            json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        if success:
            assert self.completed == len(self.events) and self.calls > 0 and self.event is None


def run(mode, original, transformed, support):
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Numerical trajectory verification requires a Linux worker with enabled assertions')
    assert transformed.read_bytes() == build_driver(original.read_bytes())
    recorder = None
    def install(args, unit, root, output, event_ids, route):
        nonlocal recorder
        import numpy as np
        import scipy
        from transvision.models.event_track_v2x import exclusive_paper_runtime, fusion, persistent_forest, tracking_v2
        from transvision.models.event_track_v2x.persistent_cache_stream import PersistentForestCacheStream
        assert recorder is None and args.execute and args.unit_index in (34, 43)
        assert (args.units_sha256, args.runtime_manifest_sha256) == (INVENTORY, MANIFEST)
        assert route is exclusive_paper_runtime and route.PersistentForestCacheStream is PersistentForestCacheStream
        assert persistent_forest.ci is tracking_v2.ci and np.__version__ == '1.26.4' and scipy.__version__ == '1.14.1'
        assert digest(args.runtime_manifest) == MANIFEST and digest(support / 'validation-plan.json') == PLAN
        plan = json.loads((support / 'validation-plan.json').read_bytes())
        case = plan['units'][args.unit_index]
        for k in ('seed', 'sequence_id', 'delay_us', 'events', 'configuration_sha256',
                  'checkpoint_sha256', 'cache_manifest_sha256', 'partition_original_bytes_sha256', 'full_schedule_sha256'):
            assert unit[k] == case[k]
        start = 'nominal-10hz:' + case['sequence_id'] + ':'
        assert event_ids == [start + f'{ordinal:06d}' for ordinal in range(221)]
        for mod in (exclusive_paper_runtime, fusion, persistent_forest, tracking_v2):
            assert Path(mod.__file__).resolve().is_relative_to(root.resolve())
        if mode == 'candidate':
            filename, name = 'positive_candidate.py', 'log_ci'
        elif mode == 'independent':
            filename, name = 'ci-control.py', 'fit'
        else:
            raise ValueError('Unknown CI study mode')
        calculate = solver(support / filename, name, plan['candidate_sources'][filename]['sha256'], np)
        runtime_file = support / 'runtime_readonly.py'
        assert digest(runtime_file) == 'ae6c868b916acdee0c64ce2a41bbc8323bad1214cff182c267790914f4c3492a'
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location('original_runtime_inspection', runtime_file)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        blas = module.inspect_numpy_blas(np)
        assert blas and all(x['threads'] == 1 for b in blas for x in b['interfaces'])
        recorder = Recorder(args.unit_index, mode, event_ids, output, np, calculate, blas)
        recorder.install(tracking_v2, fusion, PersistentForestCacheStream)
    import runpy
    success = False
    try:
        runpy.run_path(str(transformed), init_globals={'revision_install': install}, run_name='__main__')
        success = True
        assert recorder is not None
    finally:
        if recorder is not None:
            recorder.finish(success)


if __name__ == '__main__':
    # The unmodified argument tail is parsed by the frozen replay entry.
    mode, original, transformed = sys.argv[1:4]
    sys.argv = [transformed, *sys.argv[4:]]
    run(mode, Path(original), Path(transformed), Path(__file__).resolve().parent)

