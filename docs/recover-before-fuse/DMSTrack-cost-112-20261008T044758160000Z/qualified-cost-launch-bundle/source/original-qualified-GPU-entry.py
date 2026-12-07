"""Observe exact public author weights, then execute the unmodified full entry."""
import datetime, hashlib, json, pathlib, runpy, sys

b = json.loads(pathlib.Path(sys.argv[1]).read_bytes())
out = pathlib.Path(b['remote_output'])
import numpy as np
import torch, torchvision
assert sys.version.startswith('3.7.16')
assert torch.__version__ == '1.12.0+cu113' and torch.version.cuda == '11.3'
assert torchvision.__version__ == '0.13.0+cu113' and np.__version__ == '1.21.6'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert str(pathlib.Path(torch.__file__).resolve()).startswith(b['runtime_site'] + '/')
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(b['GPU_memory_cap_bytes'] / torch.cuda.get_device_properties(0).total_memory, 0)
# This integer-valued CUDA smoke does not alter author tensors or RNG settings.
x = torch.arange(64, device='cuda', dtype=torch.float64).reshape(2, 32)
w = torch.arange(96, device='cuda', dtype=torch.float64).reshape(3, 32)
actual = torch.nn.functional.linear(x, w).cpu().numpy()
expected = np.asarray([[sum(float(i * 32 + k) * float(j * 32 + k) for k in range(32)) for j in range(3)] for i in range(2)])
assert np.array_equal(actual, expected)
del x, w, actual
torch.cuda.empty_cache()
observed = []
original_load = torch.load
def observe_original_load(path, *args, **kwargs):
    # The return value and all native load arguments are passed through exactly.
    state = original_load(path, *args, **kwargs)
    name = pathlib.Path(path).name
    assert name in b['original_weight_tensor_descriptors']
    reference = b['original_weight_tensor_descriptors'][name]
    assert set(state) == set(reference) and len(state) == 34
    values = {}
    for key, tensor in state.items():
        assert tensor.device.type == 'cuda' and str(tensor.dtype) == reference[key]['dtype']
        array = tensor.detach().cpu().contiguous().numpy()
        raw = array.tobytes(order='C')
        assert list(array.shape) == reference[key]['shape']
        assert len(raw) == reference[key]['bytes'] and np.isfinite(array).all()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == reference[key]['sha256']
        values[key] = dict(shape=list(array.shape), bytes=len(raw), sha256=digest, original_loaded_device=str(tensor.device))
    observed.append(dict(path=str(path), tensors=values, load_args_unchanged=True, load_return_state_unchanged=True))
    with (out / ('actual-original-GPU-loaded-' + name + '.json')).open('x') as f:
        json.dump(observed[-1], f, indent=2); f.write('\n')
    return state
torch.load = observe_original_load
with (out / 'actual-original-CUDA113-runtime-qualification.json').open('x') as f:
    json.dump(dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__, CUDA=torch.version.cuda, CUDA_device_name=torch.cuda.get_device_name(0), CUDA_device_total_bytes=torch.cuda.get_device_properties(0).total_memory, CUDA_integer_dense_exact=True, author_main_resets_own_seed_0=True, author_source_changed=False, same_resource_measurement=False), f, indent=2); f.write('\n')
sys.argv = b['native_argv'][1:]
try:
    runpy.run_path(b['author_source'] + '/DMSTrack/main_dkf.py', run_name='__main__')
finally:
    torch.load = original_load
assert {pathlib.Path(row['path']).name for row in observed} == set(b['original_weight_tensor_descriptors'])
assert len(observed) == 2
torch.cuda.synchronize()
with (out / 'actual-original-GPU-full-entry-exit.json').open('x') as f:
    json.dump(dict(kind='DMSTrack_original_author_full_GPU_entry_returned', original_native_entry_returned=True, original_GPU_weights_loaded_without_map_location=True, all68_loaded_weight_tensors_original_SHA_exact=True, CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(), CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(), CUDA_memory_cap_bytes=b['GPU_memory_cap_bytes'], full_J_qualified=False, independent_metrics_pending=True, same_resource_measurement=False, checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), f, indent=2); f.write('\n')
