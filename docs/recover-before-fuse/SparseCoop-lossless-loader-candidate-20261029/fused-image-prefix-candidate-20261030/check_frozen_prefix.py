"""Frozen-method synthetic controls only; no real data/model/native worker call."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,random,sys,time,tracemalloc
import numpy as np
import PIL
from PIL import Image
from types import SimpleNamespace
P=Path(__file__).resolve().parent
A=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/author-source/projects/mmdet3d_plugin/datasets/pipelines')
spec=importlib.util.spec_from_file_location('candidate',P/'fused_prefix.py');candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
class Registry:
 def register_module(self):return lambda x:x
images={};reads=[]
def imread(name,color):
 reads.append((name,color));return images[name].copy()
ns={'np':np,'mmcv':SimpleNamespace(imread=imread),'PIPELINES':Registry(),'Image':Image,'__name__':'frozen_prefix_control'}
for filename,name in [('loading.py','LoadMultiViewImageFromFiles'),('augment.py','ResizeCropFlipImage')]:
 assert hashlib.sha256((A/filename).read_bytes()).hexdigest()==candidate.SOURCE_SHA[filename]
 tree=ast.parse((A/filename).read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(A/filename),'exec'),ns)
Loader=ns['LoadMultiViewImageFromFiles'];Resize=ns['ResizeCropFlipImage']
def fingerprint(x):
 if type(x) is np.ndarray:return ('array',x.dtype.str,x.shape,x.strides,x.tobytes())
 if type(x) is dict:return ('dict',tuple((k,fingerprint(v)) for k,v in x.items()))
 if type(x) in (list,tuple):return (type(x).__name__,tuple(map(fingerprint,x)))
 return (type(x).__name__,x)
def rng():return (repr(random.getstate()),repr(np.random.get_state()))
def input_record(names,aug):
 r=dict(img_filename=names,lidar2img=[np.eye(4,dtype=np.float64) for _ in names],cam_intrinsic=[np.eye(3,dtype=np.float64) for _ in names],gt_bboxes_2d=[np.array([[1.,2.,11.,12.]]) for _ in names],centers_2d=[np.array([[3.,4.]]) for _ in names],token=b'unchanged')
 if aug is not None:r['aug_config']=aug
 return r
cases=[]
def pair(name,shape,views,aug,to_float=True):
 images.clear();reads.clear()
 for i in range(views):images[str(i)]=(np.arange(np.prod(shape),dtype=np.uint32).reshape(shape)+17*i).astype(np.uint8)
 loader=Loader(to_float32=to_float);resize=Resize();fused=candidate.SourceBoundFusedImagePrefix(loader,resize)
 record=input_record(list(images),aug);before=rng()
 out_a=resize(loader(copy.deepcopy(record)));calls_a=list(reads);reads.clear()
 assert rng()==before
 out_b=fused(copy.deepcopy(record));assert rng()==before and reads==calls_a
 assert fingerprint(out_a)==fingerprint(out_b)
 assert loader.to_float32==to_float
 cases.append(dict(name=name,all_fields_bytes_layout_equal=True,RNG_equal=True,reader_call_order_equal=True,original_loader_setting_preserved=True))
small=dict(resize=.75,crop=[1,2,31,27],flip=True,rotate=13)
for channels in (3,4):
 for views in (1,2):pair('aug_channels%d_views%d'%(channels,views),(48,64,channels),views,small)
pair('no_augmentation_original_float32_retained',(48,64,3),1,None)
pair('original_to_float_false_route_retained',(48,64,3),1,small,False)
pair('identity_augmentation_uint8_full_value_range',(16,16,3),1,dict(resize=1.,crop=[0,0,16,16],flip=False,rotate=0))
pair('full_resolution_1080x1920_to544x960',(1080,1920,3),1,dict(resize=.6,crop=[96,52,1056,596],flip=True,rotate=0))
# Original class methods, not reimplemented numerical code, perform both sides.
images.clear();images['0']=np.arange(48*64*3,dtype=np.uint16).reshape(48,64,3)
try:candidate.SourceBoundFusedImagePrefix(Loader(to_float32=True),Resize())(input_record(['0'],small))
except ValueError:cases.append(dict(name='reject_non_uint8_decoder_output',passed=True))
else:raise AssertionError('nonuint8 was admitted')
# Tampered source pin must fail before reading an image.
old=candidate.SOURCE_SHA['loading.py'];candidate.SOURCE_SHA['loading.py']='0'*64
try:candidate.SourceBoundFusedImagePrefix(Loader(to_float32=True),Resize())
except ValueError:cases.append(dict(name='reject_changed_frozen_source_SHA',passed=True))
else:raise AssertionError('bad source pin admitted')
finally:candidate.SOURCE_SHA['loading.py']=old
# Exhaustive byte-domain identity underlying the removed float32->uint8 roundtrip.
allbytes=np.arange(256,dtype=np.uint8);assert allbytes.astype(np.float32).astype(np.uint8).tobytes()==allbytes.tobytes()
cases.append(dict(name='all256_uint8_values_exact_float32_roundtrip',passed=True))
# Peak is a single synthetic preprocessing diagnostic, not Linux worker PSS or I1 cost.
images.clear();images['0']=np.arange(1080*1920*3,dtype=np.uint32).reshape(1080,1920,3).astype(np.uint8)
r=input_record(['0'],dict(resize=.6,crop=[96,52,1056,596],flip=True,rotate=0));loader=Loader(to_float32=True);resize=Resize();fused=candidate.SourceBoundFusedImagePrefix(loader,resize)
peaks={}
for name,fn in [('original',lambda x:resize(loader(x))),('candidate',fused)]:
 tracemalloc.start();start=time.monotonic();out=fn(copy.deepcopy(r));elapsed=time.monotonic()-start;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks[name]=dict(Python_tracemalloc_peak_bytes=peak,shared_wall_seconds=elapsed);del out
report=dict(local_dependencies=dict(Python=sys.version,NumPy=np.__version__,Pillow=PIL.__version__,native_Linux_versions_not_claimed=True),scope='local synthetic frozen-method software controls only',controls=cases,all_passed=True,synthetic_single_image_peak_diagnostic=peaks,original_to_candidate_source=dict(path=str(P/'fused_prefix.py'),sha256=hashlib.sha256((P/'fused_prefix.py').read_bytes()).hexdigest()),frozen_sources=candidate.SOURCE_SHA,original_numeric_methods_reused=True,real_dataset_decoded=False,Linux_pipeline_or_original192workers_qualified=False,native_model_or_optimizer_run=False,OOM_fixed=False,formal_same_resource_comparison=False,remote_calls=0,teacher_modified=False,original_model_budget_tolerances_unchanged=True)
with (P/'frozen-prefix-synthetic-controls.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(dict(all_passed=True,controls=len(cases),peak_diagnostic=peaks,OOM_fixed=False)))
