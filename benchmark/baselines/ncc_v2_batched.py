"""Batch independent templates while retaining v2 direct-centred NCC semantics.
Candidate descriptors are gathered/centred once per block, reused across offsets.
No E[x^2]-E[x]^2 variance identity, FFT variance shortcut, or score renormalisation.
"""
import numpy as np

def ncc_grids(a,b,starts_yx,template,ys,xs,interval=5,batch=64):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    if a.ndim!=3 or b.ndim!=3 or a.shape[2]!=b.shape[2]:raise ValueError('HWC tensors required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('finite descriptors required')
    starts=np.asarray(starts_yx,dtype=int).reshape(-1,2)
    p=np.arange(0,template-interval+1,interval,dtype=int)
    ys=np.asarray(ys,dtype=int);xs=np.asarray(xs,dtype=int)
    if not len(p) or not len(ys) or not len(xs) or not len(starts) or batch<1:raise ValueError('nonempty sampling required')
    if starts.min()<0 or np.max(starts[:,0])+p[-1]>=a.shape[0] or np.max(starts[:,1])+p[-1]>=a.shape[1]:raise ValueError('template out of bounds')
    if ys.min()<0 or xs.min()<0 or ys.max()+p[-1]>=b.shape[0] or xs.max()+p[-1]>=b.shape[1]:raise ValueError('candidate out of bounds')
    result=np.full((len(starts),len(ys),len(xs)),np.nan)
    templates=[];variances=[];active=[]
    for i,(sy,sx) in enumerate(starts):
        av=a[np.ix_(sy+p,sx+p,np.arange(a.shape[2]))].ravel(order='C')
        if av.max()==av.min():continue
        av=av-av.mean();va=float(av@av)
        templates.append(av);variances.append(va);active.append(i)
    if not active:return result
    templates=np.ascontiguousarray(templates,dtype=np.float64)
    variances=np.asarray(variances);active=np.asarray(active)
    yy=np.repeat(ys,len(xs));xx=np.tile(xs,len(ys));flat=result.reshape(len(starts),-1)
    for k in range(0,len(yy),batch):
        y=yy[k:k+batch];x=xx[k:k+batch]
        vectors=b[y[:,None,None]+p[None,:,None],x[:,None,None]+p[None,None,:],:].reshape(len(y),-1)
        constant=vectors.max(axis=1)==vectors.min(axis=1)
        vectors-=vectors.mean(axis=1,keepdims=True)
        vb=np.einsum('ij,ij->i',vectors,vectors)
        den=np.sqrt(vb[:,None]*variances[None,:])
        valid=(~constant[:,None])&(den>1e-12)
        numerator=vectors@templates.T
        vals=np.full_like(den,np.nan);vals[valid]=numerator[valid]/den[valid]
        flat[active[:,None],np.arange(k,k+len(y))[None,:]]=vals.T
    return result
