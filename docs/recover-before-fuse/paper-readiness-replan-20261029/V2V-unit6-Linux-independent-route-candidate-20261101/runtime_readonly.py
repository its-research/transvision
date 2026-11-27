"""Observe already-loaded Linux NumPy BLAS; never set threads or GPU masks."""
import ctypes,hashlib,os,sys
from pathlib import Path

NUMPY_VERSION='1.26.4'
BLAS_SHA='9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5'

def inspect_numpy_blas(numpy):
    assert sys.platform=='linux' and sys.version_info[:2]==(3,12)
    assert numpy.__version__==NUMPY_VERSION
    paths=list((Path(numpy.__file__).parent.parent/'numpy.libs').glob('*openblas*.so'))
    assert len(paths)==1
    rows=[]
    for path in paths:
        library=ctypes.CDLL(str(path),mode=os.RTLD_NOLOAD)
        interfaces=[]
        for symbol in ['openblas_get_num_threads64_','openblas_get_num_threads_64_','openblas_get_num_threads']:
            try:getter=getattr(library,symbol)
            except AttributeError:continue
            getter.argtypes=[];getter.restype=ctypes.c_int
            threads=getter();assert threads>0
            interfaces.append(dict(symbol=symbol,threads=threads))
        assert interfaces
        digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==BLAS_SHA
        rows.append(dict(path=str(path),sha256=digest,interfaces=interfaces,RTLD_NOLOAD=True))
    return rows
