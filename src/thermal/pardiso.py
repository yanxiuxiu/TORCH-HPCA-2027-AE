from pathlib import Path
import ctypes
import os
import sys
import numpy as np
from scipy import sparse

def load_mkl():
    lib_dir = Path(sys.prefix) / 'lib'
    candidates = [
        os.environ.get('MKL_RT'),
        *(str(p) for p in sorted(lib_dir.glob('libmkl_rt.so*'), reverse=True)),
        'libmkl_rt.so',
        'libmkl_rt.so.3',
        'libmkl_rt.so.2',
    ]
    for filename in candidates:
        if filename:
            try:
                return ctypes.CDLL(filename)
            except OSError:
                pass
    raise RuntimeError('Install oneMKL or set MKL_RT to the path to libmkl_rt.so.')
def solves(G,C,B,freq,tag):
    mkl=load_mkl()
    A=sparse.triu(G,format='csr');A.sort_indices();idx=np.where(np.diff(A.indptr)>0)[0];di=A.indptr[:-1]
    assert np.array_equal(A.indices[di],idx) and len(idx)==len(C)
    ia=(A.indptr+1).astype(np.int32);ja=(A.indices+1).astype(np.int32)
    pt=np.zeros(64,dtype=np.int64);ip=np.zeros(64,dtype=np.int32);perm=np.zeros(len(C),np.int32)
    ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
    val=lambda n:ctypes.byref(ctypes.c_int(n))
    def solve(phase,shift,b):
        data=A.data.copy();data[di]+=shift*C;rhs=np.asfortranarray(b);out=np.empty_like(rhs);err=ctypes.c_int(0)
        mkl.pardiso(ptr(pt),val(1),val(1),val(2),val(phase),val(len(C)),ptr(data),ptr(ia),ptr(ja),ptr(perm),val(b.shape[1]),ptr(ip),val(0),ptr(rhs),ptr(out),ctypes.byref(err))
        if err.value:raise RuntimeError(err.value)
        if phase>0:
            residual=np.max(abs(G@out+shift*C[:,None]*out-rhs))/np.max(abs(rhs))
            assert residual<1e-7,residual
        return out

    out=[]
    for i,a in enumerate(freq):
        out.append(solve(13 if not i else 23,a,B))
        if len(freq)>10 and i%8==0:print(tag,'shift',i+1,flush=True)
    solve(-1,0,B)
    return out
