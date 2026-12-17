"""Call an unchanged author-distributed HOPC MEX through a minimal real-array ABI.

Experimental Windows-only compatibility wrapper; no MATLAB reference-runtime
equivalence claim. Always invoke untrusted/native computations in a subprocess.
"""
from pathlib import Path
import ctypes as C
import hashlib
import os
import numpy as np

ROOT = Path(__file__).resolve().parent

class OriginalHOPC:
    def __init__(self):
        core_path=ROOT / 'upstream/HOPC_pinned/denseBlockHOPC.mexw64'
        expected='50b1a70f5fc69e4093349d89a15468e2b9d1917e9eebde88aebd271a24a463fd'
        if hashlib.sha256(core_path.read_bytes()).hexdigest()!=expected:
            raise RuntimeError('This ABI adapter is validated only for the pinned MEX binary')
        self._dirs = [os.add_dll_directory(str(ROOT / 'native_adapter')),
                      os.add_dll_directory(str(ROOT / 'upstream/HOPC_pinned'))]
        self.mx = C.CDLL(str(ROOT / 'native_adapter/libmx.dll'))
        self.mex = C.CDLL(str(ROOT / 'native_adapter/libmex.dll'))
        self.core = C.CDLL(str(core_path))
        self.mx.mxCreateNumericArray_700.argtypes = [C.c_int,C.POINTER(C.c_int),C.c_int,C.c_int]
        self.mx.mxCreateNumericArray_700.restype = C.c_void_p
        for name, restype in [('mxGetClassID',C.c_int),('mxGetNumberOfDimensions_700',C.c_int),
                              ('mxGetDimensions_700',C.POINTER(C.c_int)),('mxGetData',C.c_void_p),
                              ('adapterDestroyArray',None),('mxGetScalar',C.c_double)]:
            f=getattr(self.mx,name); f.argtypes=[C.c_void_p]; f.restype=restype
        self.core.mexFunction.argtypes=[C.c_int,C.POINTER(C.c_void_p),C.c_int,C.POINTER(C.c_void_p)]
        self.core.mexFunction.restype=None

    def array(self, a):
        a=np.asarray(a)
        if a.ndim==0:a=a.reshape(1,1)
        if a.dtype not in (np.dtype('float32'),np.dtype('float64')):raise TypeError(a.dtype)
        a=np.asfortranarray(a)
        dims=(C.c_int*a.ndim)(*a.shape)
        out=self.mx.mxCreateNumericArray_700(a.ndim,dims,7 if a.dtype==np.float32 else 6,0)
        C.memmove(self.mx.mxGetData(out),a.ctypes.data,a.nbytes)
        return out

    def numpy(self, p):
        nd=self.mx.mxGetNumberOfDimensions_700(p)
        shape=tuple(self.mx.mxGetDimensions_700(p)[i] for i in range(nd))
        cls=self.mx.mxGetClassID(p)
        if cls not in (6,7):raise TypeError(cls)
        ct=C.c_double if cls==6 else C.c_float
        buf=C.cast(self.mx.mxGetData(p),C.POINTER(ct))
        return np.ctypeslib.as_array(buf,shape=(int(np.prod(shape)),)).reshape(shape,order='F').copy()

    def describe(self, image, cellsize=3, orbin=8, ncells=3):
        a=np.asarray(image,dtype=np.float32)
        if a.ndim!=2 or min(a.shape)<32 or not np.isfinite(a).all():raise ValueError('finite 2D input of at least 32 pixels required')
        if (cellsize,orbin,ncells)!=(3,8,3):raise ValueError('adapter validation is limited to original wrapper defaults')
        args=[self.array(a)]+[self.array(np.float64(v)) for v in (cellsize,orbin,ncells)]
        out=(C.c_void_p*1)()
        try:
            self.core.mexFunction(1,out,len(args),(C.c_void_p*len(args))(*args))
            if not out[0]:raise RuntimeError('MEX returned no array')
            return self.numpy(out[0])
        finally:
            for p in args:self.mx.adapterDestroyArray(p)
            if out[0]:self.mx.adapterDestroyArray(out[0])

def get_desc(desc, y, x, template_rad, interval=5):
    """Literal getDesc.m translation; y/x are MATLAB ONE-BASED centres.

    Return [channels, sampled columns, sampled rows], matching permute([3,2,1]).
    Derived index logic: Yuanxin Ye, HOPC repository commit
    bb0aa72e9cbaf70a9892a4bb709fd8ae435beb8f, https://github.com/yeyuanxin110/HOPC.
    Original accompanying research-use notice retained below:

    Permission to use, copy, or modify this software and its documentation
    for educational and research purposes only and without fee is here
    granted, provided that this copyright notice and the original authors'
    names appear on all copies and supporting documentation. This program
    shall not be used, rewritten, or adapted as the basis of a commercial
    software or hardware product without first obtaining permission of the
    authors. The authors make no representations about the suitability of
    this software for any purpose. It is provided "as is" without express
    or implied warranty.
    """
    h,w,_=desc.shape
    y0=max(y-template_rad,1); y1=min(y+template_rad-interval,h)
    x0=max(x-template_rad,1); x1=min(x+template_rad-interval,w)
    return desc[y0-1:y1:interval,x0-1:x1:interval,:].transpose(2,1,0)

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

if __name__=='__main__':
    import json
    core=OriginalHOPC()
    x=np.arange(40*48,dtype=np.float32).reshape(40,48)
    p=core.array(x)
    assert np.array_equal(core.numpy(p),x)
    core.mx.adapterDestroyArray(p)
    a=core.describe(x)
    print(json.dumps({'shape':list(a.shape),'dtype':str(a.dtype),'finite':bool(np.isfinite(a).all()),'min':float(a.min()),'max':float(a.max())}))
