"""Inspect already-loaded NumPy OpenBLAS; never load another BLAS or set threads."""
import ctypes, hashlib, os
from pathlib import Path

def inspect_numpy_blas(numpy):
 rows=[]
 for path in Path(numpy.__file__).parent.glob('**/*openblas*.dylib'):
  lib=ctypes.CDLL(str(path),mode=os.RTLD_NOLOAD)
  observed=[]
  for name in ['openblas_get_num_threads64_','openblas_get_num_threads_64_','openblas_get_num_threads']:
   try:fn=getattr(lib,name)
   except AttributeError:continue
   fn.argtypes=[];fn.restype=ctypes.c_int;observed.append({'symbol':name,'threads':fn()})
  assert observed and all(r['threads']==1 for r in observed)
  h=hashlib.sha256()
  with path.open('rb') as stream:
   for b in iter(lambda:stream.read(1048576),b''):h.update(b)
  rows.append({'path':str(path),'sha256':h.hexdigest(),'interfaces':observed,'RTLD_NOLOAD':True})
 assert len(rows)==1
 return rows
