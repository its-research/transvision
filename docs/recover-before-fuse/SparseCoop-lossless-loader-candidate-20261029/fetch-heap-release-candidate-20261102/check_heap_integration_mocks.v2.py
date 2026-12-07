"""Explicit mock software control; does not import the real Torch or a model."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import types

assert 'torch' not in sys.modules
checks = []
base_calls = []


class OriginalInitializer:
    def __init__(self):
        self.calls = 0
        self.value = {'original_return': object()}

    def __call__(self, worker_id):
        assert worker_id == 0
        self.calls += 1
        return self.value


class MockGC:
    def __init__(self, *args, **kwargs):
        base_calls.append((args, kwargs))
        self.num_workers = args[2]
        self.prefetch_factor = kwargs.get('_prefetch', 2)
        self.persistent_workers = kwargs.get('_persistent', False)
        self.transport_rank = 3
        self.worker_init_fn = OriginalInitializer()
        self.gc_window = types.SimpleNamespace(parent_pid=os.getpid())


class OriginalSourceLoader:
    pass


DataLoader = OriginalSourceLoader


def original_builder(dataset, batch, workers, GPUs, dist=True, seed=1337):
    return DataLoader(dataset, batch, workers, GPUs, dist=dist, seed=seed)


def mock_GC_bind(original):
    env = dict(original.__globals__)
    env['DataLoader'] = MockGC
    bound = types.FunctionType(original.__code__, env, original.__name__, original.__defaults__, original.__closure__)
    bound.__kwdefaults__ = original.__kwdefaults__
    return bound


gc_module = types.ModuleType('gc_native_loader')
gc_module.GCForkNativeLoader = MockGC
gc_module.bind_gc_original_native_builder = mock_GC_bind
sys.modules['gc_native_loader'] = gc_module
frozen = types.ModuleType('compare_frozen_pipeline_boundary')
frozen.rng_digest = lambda: hashlib.sha256(repr(random.getstate()).encode()).hexdigest()
sys.modules['compare_frozen_pipeline_boundary'] = frozen
torch = types.ModuleType('torch')
torch.__path__ = []
torch.__version__ = '1.13.0+cu116'  # Mock label; not actual runtime qualification.
utils = types.ModuleType('torch.utils')
utils.__path__ = []
data = types.ModuleType('torch.utils.data')
payload = {'live_data': bytearray(range(128))}


class Kind:
    @staticmethod
    def create_fetcher(*args, **kwargs):
        return types.SimpleNamespace(fetch=lambda index: payload)


data._DatasetKind = Kind
data.get_worker_info = lambda: types.SimpleNamespace(id=0, num_workers=24)
torch.utils = utils
utils.data = data
sys.modules.update({'torch': torch, 'torch.utils': utils, 'torch.utils.data': data})
import heap_gc_native_loader as candidate

bound = candidate.bind_heap_gc_original_native_builder(original_builder)
assert bound.__code__ is original_builder.__code__
assert bound.__defaults__ == original_builder.__defaults__ and bound.__closure__ is original_builder.__closure__
assert original_builder.__globals__['DataLoader'] is OriginalSourceLoader
checks.append('original author-builder code defaults closure and parent globals preserved')
dataset = object()
loader = bound(dataset, 6, 24, 8, dist=True, seed=1337)
assert isinstance(loader, candidate.HeapReleaseGCNativeLoader)
assert base_calls[-1] == ((dataset, 6, 24, 8), {'dist': True, 'seed': 1337})
assert len(base_calls) == 1
checks.append('original superclass receives exact original arguments once')
for kwargs in [{'_prefetch': 1}, {'_persistent': True}]:
    try:
        candidate.HeapReleaseGCNativeLoader(dataset, 6, 24, 8, **kwargs)
    except ValueError:
        pass
    else:
        raise AssertionError('changed worker/prefetch contract accepted')
    checks.append('reject altered original configuration ' + repr(kwargs))
try:
    candidate.HeapReleaseGCNativeLoader(dataset, 6, 23, 8)
except ValueError:
    pass
else:
    raise AssertionError('changed workers accepted')
checks.append('reject worker count change')

def wrong_bind(original):
    return original

good = candidate.bind_gc_original_native_builder
candidate.bind_gc_original_native_builder = wrong_bind
try:
    candidate.bind_heap_gc_original_native_builder(original_builder)
except ValueError:
    pass
else:
    raise AssertionError('wrong original GC source namespace accepted')
candidate.bind_gc_original_native_builder = good
checks.append('reject unbound original GC loader class')
root = Path('mock-integration-receipts-v2').absolute()
root.mkdir(exist_ok=False)
before_factory = Kind.create_fetcher
state = random.getstate()
read_fd, write_fd = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(read_fd)
    try:
        os.environ['QUALIFICATION_OUTPUT'] = str(root)
        original = loader.worker_init_fn.original
        assert original.calls == 0
        returned = loader.worker_init_fn(0)
        assert returned is original.value and original.calls == 1
        initialized_child_state = random.getstate()
        fetcher = Kind.create_fetcher('map', None, True, None, False)
        assert fetcher.fetch(0) is payload
        assert fetcher.fetch(1) is payload
        assert fetcher.fetch(2) is payload
        assert payload['live_data'] == bytearray(range(128)) and random.getstate() == initialized_child_state
        installed = json.loads((root / 'heap-install-rank-3-id-0.json').read_bytes())
        records = [json.loads(x) for x in (root / 'heap-fetch-rank-3-id-0.jsonl').read_bytes().splitlines()]
        assert installed['pid'] == os.getpid() and installed['parent_pid'] == os.getppid()
        assert installed['original_initializer_RNG'] == installed['after_heap_installation_RNG']
        assert installed['original_initializer_completed_once'] is True
        assert [r['fetch_calls'] for r in records] == [1, 2]
        assert fetcher.fetch.calls == 3
        assert all(r['pid'] == os.getpid() and r['rank'] == 3 and r['worker_id'] == 0 for r in records)
        os.write(write_fd, json.dumps(dict(mock_child_passed=True, original_initializer_calls=original.calls,
                                         fetch_calls=fetcher.fetch.calls, recorded_calls=len(records), pid=os.getpid())).encode())
    except BaseException as exc:
        os.write(write_fd, json.dumps({'error': repr(exc)}).encode())
        os._exit(1)
    os._exit(0)
os.close(write_fd)
raw = os.read(read_fd, 65536)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, raw
child = json.loads(raw)
assert child['pid'] == pid
assert Kind.create_fetcher is before_factory and not hasattr(Kind, '_rbf_heap_release_owner')
assert random.getstate() == state
checks += ['real fork mock original initializer invoked once and return identity retained',
           'real fork mock original fetch payload identity preserved across three calls',
           'heap release invoked on each fetch, evidence limited to first two',
           'child install evidence PID parent RNG and source hashes recorded',
           'parent factory and Python RNG unchanged after child exits']
summary = dict(kind='mock_heap_loader_integration_software_controls_only', checks=checks,
               control_count=len(checks), child=child, actual_Torch_or_native_pipeline_imported=False,
               actual_Py38_runtime_qualified=False, pipeline_or_model_executed=False,
               child_RNG_compared_with_same_child_after_original_initializer=True,
               memory_benefit_proven=False, native_eight_rank_qualified=False)
Path('heap-integration-mock-controls-v2.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary))
