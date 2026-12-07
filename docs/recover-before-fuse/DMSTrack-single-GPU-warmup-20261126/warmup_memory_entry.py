"""One diagnostic warmup through the frozen native GPU entry.

No invocation at import. Source, input, runtime, cgroup and output admission
belong to the launcher. This never declares formal same-resource acceptance.
"""
import ast
import contextlib
import datetime
import hashlib
import json
import pathlib
import runpy
import sys
import time
import traceback
import types

from memory_observer import MemoryObserver
from native_cost_timing import NativeFrameTiming, execute_author_source


def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def instrument_weight_validation(source, filename, expected_sha256):
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError('frozen GPU entry SHA differs')
    tree = ast.parse(source, filename=filename)
    if any(isinstance(node, ast.Name) and node.id == '_rbf_memory_phase'
           for node in ast.walk(tree)):
        raise ValueError('reserved observation name already exists')
    funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == 'observe_original_load']
    if len(funcs) != 1:
        raise ValueError('unique frozen weight validator required')
    function = funcs[0]
    loops = [node for node in function.body if isinstance(node, ast.For)]
    if len(loops) != 1:
        raise ValueError('unique frozen tensor verification loop required')
    loop = loops[0]
    wanted = ast.parse('for key, tensor in state.items():\n pass').body[0]
    if ast.dump(loop.target) != ast.dump(wanted.target) or ast.dump(loop.iter) != ast.dump(wanted.iter):
        raise ValueError('frozen tensor iteration differs')
    original = ast.dump(tree, include_attributes=False)
    index = function.body.index(loop)
    wrapper = ast.With(items=[ast.withitem(
        context_expr=ast.Call(func=ast.Name(id='_rbf_memory_phase', ctx=ast.Load()),
                              args=[ast.Str(s='original_weight_tensor_verification')],
                              keywords=[]), optional_vars=None)], body=[loop])
    function.body[index] = wrapper
    code = compile(ast.fix_missing_locations(tree), filename, 'exec')
    function.body[index] = loop
    if ast.dump(tree, include_attributes=False) != original:
        raise ValueError('observation does not restore exact frozen AST')
    return code


@contextlib.contextmanager
def observed_phase(observer, label):
    observer.sample(label + '_before')
    try:
        yield
    except BaseException as error:
        observer.sample(label + '_exception', {'type': type(error).__name__})
        raise
    else:
        observer.sample(label + '_after')


class CombinedObservation:
    def __init__(self, observer, timer):
        self.observer = observer
        self.timer = timer

    @contextlib.contextmanager
    def frame(self, sequence, frame):
        with self.observer.frame(sequence, frame):
            with self.timer.frame(sequence, frame):
                yield

    @contextlib.contextmanager
    def core(self):
        with self.observer.core():
            with self.timer.core():
                yield


def execute_qualified(code, filename, phase_callback):
    previous = sys.modules.get('__main__')
    module = types.ModuleType('__main__')
    module.__dict__.update(__file__=filename, __package__='', __spec__=None,
                           __cached__=None, __loader__=None,
                           _rbf_memory_phase=phase_callback)
    sys.modules['__main__'] = module
    try:
        exec(code, module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop('__main__', None)
        else:
            sys.modules['__main__'] = previous


def main(specification_path):
    if sys.platform != 'linux':
        raise RuntimeError('remote Linux required')
    spec = json.loads(pathlib.Path(specification_path).read_text())
    base = spec['original_native_binding']
    for record in spec['frozen_source_files']:
        if sha(record['path']) != record['sha256']:
            raise ValueError('admitted source identity changed')
    if base['CPU_threads'] != 2 or base['original_native_num_epochs'] != 0:
        raise ValueError('original CPU threads or native inference mode changed')
    if base['GPU_memory_cap_bytes'] != 6442450944 or base['CPU_memory_cap_bytes'] != 6442450944:
        raise ValueError('original resource caps changed')
    cgroup_path = pathlib.Path(spec['cgroup_directory'])
    own = pathlib.Path('/proc/self/cgroup').read_text().strip()
    if not own.startswith('0::/') or cgroup_path != pathlib.Path('/sys/fs/cgroup') / own[4:]:
        raise ValueError('own cgroup mapping not bound')
    if (cgroup_path / 'memory.max').read_text().strip() != '6442450944':
        raise ValueError('original memory cap not enforced')
    entry = pathlib.Path(spec['original_entry_path'])
    code = instrument_weight_validation(entry.read_bytes(), str(entry), base['entry_source_sha256'])
    source = pathlib.Path(base['author_source']) / 'DMSTrack/main_dkf.py'
    expected = base['original_source_files']['DMSTrack/main_dkf.py']['sha256']
    if sha(source) != expected:
        raise ValueError('frozen author entry SHA differs')
    out = pathlib.Path(spec['output']);out.mkdir()
    bound = dict(base)
    bound['remote_output'] = str(out)
    argv = list(base['native_argv'])
    option = argv.index('--save_dir_prefix')
    argv[option + 1] = str(out / 'native-output/native-results')
    bound['native_argv'] = argv
    binding_path = out / 'original-native-phase-binding.json'
    binding_path.write_text(json.dumps(bound, indent=2))
    receipt = {'phase': 'warmup', 'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'automatic_retry': False, 'formal_cost_accepted': False,
               'diagnostic_shared_desktop_GPU_not_exclusive_performance': True}
    (out / 'started.json').write_text(json.dumps(receipt, indent=2))
    started = time.perf_counter()
    old_argv, old_run_path = list(sys.argv), runpy.run_path
    timer = None
    try:
        with (out / 'memory-observations.jsonl').open('x') as memory, (out / 'native-frame-times.jsonl').open('x') as times:
            with MemoryObserver(memory, cgroup_directory=cgroup_path) as observer:
                with observed_phase(observer, 'runtime_import'):
                    import numpy as np
                    import torch
                observer.torch = torch
                timer = NativeFrameTiming(times, torch.cuda.synchronize)
                combined = CombinedObservation(observer, timer)

                def observed_run_path(path_name, init_globals=None, run_name=None):
                    if pathlib.Path(path_name).resolve() == source.resolve():
                        if init_globals is not None or run_name != '__main__':
                            raise ValueError('unexpected native run_path invocation')
                        return execute_author_source(source, expected, combined)
                    return old_run_path(path_name, init_globals=init_globals, run_name=run_name)

                runpy.run_path = observed_run_path
                sys.argv = [str(entry), str(binding_path)]
                with observer.loader(torch, 'load', 'checkpoint_deserialization'):
                    with observer.loader(np, 'load', 'numpy_file_load'):
                        execute_qualified(code, str(entry), lambda label: observed_phase(observer, label))
                if timer.completed != 1993 or timer.failed != 0:
                    raise ValueError('complete native warmup frame coverage missing')
        receipt['status'] = 'native_warmup_returned_independent_readback_pending'
    except BaseException as error:
        receipt.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error))
        (out / 'failure.txt').write_text(traceback.format_exc())
    finally:
        runpy.run_path = old_run_path
        sys.argv = old_argv
        receipt.update(finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       full_entry_wall_seconds=time.perf_counter() - started,
                       completed_frame_rows=timer.completed if timer else 0,
                       failed_frame_rows=timer.failed if timer else 0)
        (out / 'native-cost-phase-observation.json').write_text(json.dumps(receipt, indent=2))
    return 0 if receipt['status'] == 'native_warmup_returned_independent_readback_pending' else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
