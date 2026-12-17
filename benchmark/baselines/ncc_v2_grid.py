"""Evaluate the validated direct-centred NCC rule only at requested origins.
No FFT variance shortcut. Sampling, exact-constant rejection and cutoff are v2.
"""
import numpy as np

def ncc_grid(a,b,start_yx,template,ys,xs,interval=5,batch=32):
 a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
 if a.ndim!=3 or b.ndim!=3 or a.shape[2]!=b.shape[2]:raise ValueError('HWC tensors required')
 if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('finite descriptors required')
 sy,sx=map(int,start_yx);p=np.arange(0,template-interval+1,interval,dtype=int)
 ys=np.asarray(ys,dtype=int);xs=np.asarray(xs,dtype=int)
 if not len(p) or not len(ys) or not len(xs):raise ValueError('nonempty sampling required')
 if sy<0 or sx<0 or sy+p[-1]>=a.shape[0] or sx+p[-1]>=a.shape[1]:raise ValueError('template out of bounds')
 if ys.min()<0 or xs.min()<0 or ys.max()+p[-1]>=b.shape[0] or xs.max()+p[-1]>=b.shape[1]:raise ValueError('candidate out of bounds')
 av=a[np.ix_(sy+p,sx+p,np.arange(a.shape[2]))].ravel(order='C')
 result=np.full((len(ys),len(xs)),np.nan)
 if av.max()==av.min():return result
 av=av-av.mean();va=float(av@av)
 for iy,y in enumerate(ys):
  for x0 in range(0,len(xs),batch):
   xx=xs[x0:x0+batch]
   vectors=b[y+p[:,None,None],xx[None,:,None]+p[None,None,:],:].transpose(1,0,2,3).reshape(len(xx),-1)
   constant=vectors.max(axis=1)==vectors.min(axis=1)
   vectors-=vectors.mean(axis=1,keepdims=True)
   den=np.sqrt(va*np.einsum('ij,ij->i',vectors,vectors));valid=(~constant)&(den>1e-12)
   vals=np.full(len(xx),np.nan);vals[valid]=(vectors[valid]@av)/den[valid];result[iy,x0:x0+len(xx)]=vals
 return result

def decode(score,axis,truth):
 f=np.isfinite(score)
 if not f.any():return dict(valid=False,success3=False,status='undefined_NCC',estimated_yx=None,error_px=None,finite_candidates=0,peak=None,peak_ties=0)
 peak=float(score[f].max());lo=float(score[f].min())
 if peak-lo<=max(abs(peak),abs(lo),1e-300)*1e-12:return dict(valid=False,success3=False,status='flat_NCC',estimated_yx=None,error_px=None,finite_candidates=int(f.sum()),peak=peak,peak_ties=0)
 iy,ix=np.unravel_index(np.argmax(np.where(f,score,-np.inf).ravel(order='C')),score.shape)
 est=[int(axis[iy]),int(axis[ix])];err=float(np.linalg.norm(np.asarray(est)-truth))
 return dict(valid=True,success3=err<3,status='ok',estimated_yx=est,error_px=err,finite_candidates=int(f.sum()),peak=peak,peak_ties=int((score==peak).sum()))
