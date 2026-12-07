"""Compile only source-pinned production state operators/classes; no NN/framework imports, no rewritten math."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,json,math,sys,types
from collections import OrderedDict
import numpy as np
P=Path(__file__).resolve().parent
SELECTION={'arrays.py':['immutable_float64'],'fusion.py':['CIFusion','_inputs','covariance_intersection'],'prediction_features.py':['wrap_angle'],'tracking_v2.py':['propagate','ci'],'recoverable_states.py':['_state'],'identity_forest.py':['IdentityNode','digest'],'forest_tracking.py':['RawIdentityDetection'],'detection_cache_v2.py':['canonical']}
METHODS=['_prefix','_observation','_charge_state','_ensure_state','_predict']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def build(mode):
 assert mode in ('original','candidate') and not sys.flags.optimize
 preparation=json.loads((P/'candidate-preparation.json').read_bytes());sources=preparation['original_sources'];nodes=[];source_asts={}
 for name,names in SELECTION.items():
  path=Path(sources[name]['path']);assert sha(path)==sources[name]['sha256'];tree=ast.parse(path.read_bytes())
  for wanted in names:
   matches=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==wanted];assert len(matches)==1
   nodes.append(copy.deepcopy(matches[0]));source_asts[name+':'+wanted]=hashlib.sha256(ast.dump(matches[0],include_attributes=False).encode()).hexdigest()
 path=Path(sources['persistent_forest.py']['path']) if mode=='original' else Path(preparation['candidate_source'])
 assert sha(path)==(sources['persistent_forest.py']['sha256'] if mode=='original' else preparation['candidate_sha256'])
 tree=ast.parse(path.read_bytes());prefix=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_Prefix');nodes.append(copy.deepcopy(prefix))
 raw=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_raw');nodes.append(copy.deepcopy(raw));source_asts['kernel:_raw']=hashlib.sha256(ast.dump(raw,include_attributes=False).encode()).hexdigest()
 owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and any(isinstance(f,ast.FunctionDef) and f.name=='_ensure_state' for f in n.body));methods=[]
 for wanted in METHODS:
  found=next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name==wanted);methods.append(copy.deepcopy(found));source_asts['kernel:'+wanted]=hashlib.sha256(ast.dump(found,include_attributes=False).encode()).hexdigest()
 nodes.append(ast.ClassDef(name='ExactStateKernel',bases=[],keywords=[],body=methods,decorator_list=[]))
 future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0);tree=ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[]))
 module=types.ModuleType('source_bound_state_'+mode);module.__file__=str(path);sys.modules[module.__name__]=module
 module.__dict__.update(np=np,math=math,json=json,hashlib=hashlib,dataclass=dataclasses.dataclass,OrderedDict=OrderedDict,_PREFIX_CACHE_MISS=object())
 exec(compile(tree,str(path)+'#exact-state-operators','exec'),module.__dict__)
 # Resolve every LOAD_GLOBAL used by source functions and nested functions before real-data execution.
 import dis,builtins
 def unresolved(code):
  missing={instruction.argval for instruction in dis.get_instructions(code) if instruction.opname in ('LOAD_GLOBAL','LOAD_NAME') and instruction.argval not in module.__dict__ and not hasattr(builtins,instruction.argval)}
  for value in code.co_consts:
   if isinstance(value,types.CodeType):missing.update(unresolved(value))
  return missing
 checked=[]
 for name in [*sum(SELECTION.values(),[]),'_raw']:
  value=module.__dict__[name]
  if isinstance(value,types.FunctionType):assert not unresolved(value.__code__),(name,unresolved(value.__code__));checked.append(name)
 for name in METHODS:
  function=getattr(module.ExactStateKernel,name);assert not unresolved(function.__code__),(name,unresolved(function.__code__));checked.append(name)
 module.checked_source_global_dependencies=checked
 return module,source_asts
if __name__=='__main__':
 original,old=build('original');candidate,new=build('candidate');assert {key for key in old if old[key]!=new[key]}=={'kernel:_predict'}
 print(json.dumps({'both_exact_state_kernels_compiled':True,'math_and_charge_AST_identical':True,'no_real_database_or_model_executed':True,'NumPy':np.__version__}))
