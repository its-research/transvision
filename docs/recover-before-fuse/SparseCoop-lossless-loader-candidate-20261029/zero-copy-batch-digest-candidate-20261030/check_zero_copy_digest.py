"""Local software byte/RNG and Python temporary-allocation controls; no model."""
from pathlib import Path
import importlib.util,sys,json,datetime,tracemalloc,time,gc,hashlib
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'test-support'))
import numpy as np
import torch
from mmcv.parallel import DataContainer

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=load('frozen_boundary',P.parent/'native-eight-rank-integration/compare_frozen_pipeline_boundary.py')
new=load('candidate_boundary',P/'compare_frozen_pipeline_boundary.py')
cases={
 'contiguous_float32':torch.arange(60,dtype=torch.float32).reshape(3,4,5),
 'noncontiguous_tensor':torch.arange(60,dtype=torch.float32).reshape(3,4,5).transpose(0,1),
 'offset_contiguous':torch.arange(61,dtype=torch.float32)[1:],
 'scalar_tensor':torch.tensor(-0.0,dtype=torch.float32),
 'empty_tensor':torch.empty((0,3),dtype=torch.float32),
 'integer_tensor':torch.arange(11,dtype=torch.int64),
 'float64_tensor':torch.tensor([0.0,-0.0,float('inf'),float('-inf')],dtype=torch.float64),
 'signed_zero_nan_float32':torch.tensor([0.0,-0.0,float('nan'),float('inf')],dtype=torch.float32),
 'C_array':np.arange(20,dtype=np.float32).reshape(4,5),
 'Fortran_array':np.asfortranarray(np.arange(20,dtype=np.float32).reshape(4,5)),
 'strided_array':np.arange(20,dtype=np.float32)[::2],
 'object_array':np.array([1,'x',None],dtype=object),
 'datetime_array':np.array(['2020-01-01'],dtype='datetime64[D]'),
 'nested_batch':{'img':DataContainer([torch.arange(24,dtype=torch.float32).reshape(2,1,3,2,2)],stack=True),'meta':DataContainer([{'frame':'000272','array':np.arange(4),'signed':-0.0}],cpu_only=True),'tuple':(True,b'abc',None,np.int64(7))},
}
results=[]
for name,value in cases.items():
    before=old.rng_digest();a=old.fingerprint(value);b=new.fingerprint(value)
    assert a==b and old.digest(value)==new.digest(value),name
    assert before==old.rng_digest(),name
    results.append(dict(case=name,full_recursive_fingerprint_and_digest_equal=True,RNG_unchanged=True))
for name,value in [('requires_grad',torch.ones(2,requires_grad=True)),('unsupported',object()),('nonCPU_meta',torch.empty(2,device='meta'))]:
    errors=[]
    for m in [old,new]:
        try:m.digest(value)
        except (ValueError,TypeError) as e:errors.append(type(e).__name__)
        else:raise AssertionError('Bad input accepted '+name)
    assert errors[0]==errors[1];results.append(dict(case=name,original_rejection_preserved=errors[0]))
# Actual original single-rank image shape; deterministic values, no model/dataset.
image=torch.arange(6*1*3*544*960,dtype=torch.float32).reshape(6,1,3,544,960)
batch={'img':DataContainer([image],stack=True),'meta':[{'side':'vehicle-side','rank':0}]}
def measure(module):
    gc.collect();tracemalloc.start();start=time.monotonic();digest=module.digest(batch);wall=time.monotonic()-start;current,peak=tracemalloc.get_traced_memory();tracemalloc.stop();return dict(digest=digest,wall_seconds=wall,Python_tracemalloc_peak_bytes=peak)
before=old.rng_digest();a=measure(old);b=measure(new);assert a['digest']==b['digest'] and before==old.rng_digest();raw=image.numel()*image.element_size();assert raw==37601280;assert a['Python_tracemalloc_peak_bytes']>=raw and b['Python_tracemalloc_peak_bytes']<raw//16
assert isinstance(new._tensor_C_order_bytes(image),memoryview)
report=dict(at=datetime.datetime.now().astimezone().isoformat(),controls=results,original_rank_image_shape=list(image.shape),raw_image_bytes=raw,baseline=a,candidate=b,all_large_complete_batch_digest_and_RNG_equal=True,full_image_Python_bytes_copy_avoided=True,native_Linux_pipeline_or192worker_memory_qualified=False,OOM_fixed=False,model_or_optimizer_executed=False,resource_limits_or_GPU_environment_changed=False,wall_time_scope='local shared-load software diagnostic only, not formal same-resource comparison',dependencies=dict(Python=sys.version,numpy=np.__version__,torch=torch.__version__,DataContainer_test_support=True),source_proof_SHA=hashlib.sha256((P/'source-diff-proof.json').read_bytes()).hexdigest())
(P/'local-byte-RNG-temporary-memory-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('controls','dependencies')}))
