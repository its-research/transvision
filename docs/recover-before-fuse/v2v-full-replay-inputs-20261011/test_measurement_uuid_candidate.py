import importlib.util
from pathlib import Path
from types import SimpleNamespace as N
import pytest
spec=importlib.util.spec_from_file_location('measurement_candidate',Path(__file__).with_name('rbf_gpu_replay_measurement_UUID_compatibility_candidate.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
U='GPU-expected'
def test_native_uuid_matches():
    assert m.physical_gpu_uuid(None,None,N(uuid=U),U)==U
def test_native_uuid_mismatch():
    with pytest.raises(ValueError):m.physical_gpu_uuid(None,None,N(uuid='GPU-other'),U)
@pytest.mark.parametrize('system,visible,index,count',[('GPU-other',U,0,1),(U,'GPU-other',0,1),(U,U,1,1),(U,U,0,2),(U+'\nGPU-other',U,0,1)])
def test_older_uuid_rejects_ambiguity(monkeypatch,system,visible,index,count):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',visible);monkeypatch.setattr('subprocess.check_output',lambda *a,**kw:system)
    with pytest.raises(ValueError):m.physical_gpu_uuid(N(cuda=N(device_count=lambda:count)),N(index=index),N(),U)
def test_older_uuid_exact_binding(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',U);monkeypatch.setattr('subprocess.check_output',lambda *a,**kw:U)
    assert m.physical_gpu_uuid(N(cuda=N(device_count=lambda:1)),N(index=0),N(),U)==U

def fake_torch(uuid):
    cuda=N(get_device_properties=lambda device:N(uuid=uuid,name='synthetic'),synchronize=lambda *a:None,
        reset_peak_memory_stats=lambda *a:None,mem_get_info=lambda *a:(8,16),memory_allocated=lambda *a:2,
        memory_reserved=lambda *a:4,max_memory_allocated=lambda *a:2,max_memory_reserved=lambda *a:4,
        set_device=lambda *a:None)
    return N(device=lambda name:N(type='cuda',index=0,__str__=lambda:'cuda:0'),cuda=cuda,
        __version__='synthetic',version=N(cuda='synthetic'),backends=N(cuda=N(matmul=N(allow_tf32=False)),cudnn=N(allow_tf32=False)))

def test_mismatch_never_calls_replay(monkeypatch,tmp_path):
    import sys
    monkeypatch.setitem(sys.modules,'torch',fake_torch('GPU-other'))
    calls=[]
    with pytest.raises(ValueError):m.measure_replay(lambda **kw:calls.append(kw),device='cuda:0',output=tmp_path/'rejected',expected_gpu_uuid=U)
    assert calls==[] and not (tmp_path/'rejected').exists()

def test_replay_exception_persists_terminal_measurement(monkeypatch,tmp_path):
    import sys,json
    monkeypatch.setitem(sys.modules,'torch',fake_torch(U))
    def fail(**kw):raise RuntimeError('synthetic replay failure')
    out=tmp_path/'failure'
    with pytest.raises(RuntimeError,match='synthetic replay failure'):
        m.measure_replay(fail,device='cuda:0',output=out,expected_gpu_uuid=U)
    evidence=json.loads((out/'GPU-runtime-measurement.json').read_text())
    assert evidence['replay_failure']=={'type':'RuntimeError','message':'synthetic replay failure'}
    assert evidence['sampler_finished'] and evidence['completed_events'] is None
    assert evidence['GPU_uuid']==U and not evidence['isolated_performance_or_paper_acceptance']
