"""Author learned matchers plus a fixed, GT-free translation vote decoder."""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import sys
HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME/'_deps'))
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

WORK = 512
RADIUS = 160
STEP = 2
INLIER_RADIUS = 3.0
MIN_INLIERS = 3

def support_mask(a, b, template_size):
    """Coordinates are in the common 512px work frames, not original images."""
    tr = (WORK-template_size)//2
    ss = tr-RADIUS
    size = template_size+2*RADIUS
    return (np.isfinite(a).all(1) & np.isfinite(b).all(1) &
            (a[:,0]>=tr) & (a[:,0]<tr+template_size) &
            (a[:,1]>=tr) & (a[:,1]<tr+template_size) &
            (b[:,0]>=ss) & (b[:,0]<ss+size) &
            (b[:,1]>=ss) & (b[:,1]<ss+size))

def decode_matches(a, b, template_size):
    """Maximise unweighted 3px translation consensus on the frozen 161x161 grid.

    Tie order: larger count, lower sum squared inlier residual, row-major grid.
    No continuous refinement, target reference, fitting or threshold tuning.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1,2)
    b = np.asarray(b, dtype=np.float64).reshape(-1,2)
    if a.shape != b.shape:
        raise ValueError('Mismatch in author correspondence arrays')
    mask = support_mask(a,b,template_size)
    aa,bb = a[mask],b[mask]
    dxy = bb-aa
    side = 2*RADIUS//STEP+1
    counts = np.zeros((side,side),dtype=np.int32)
    residual = np.zeros((side,side),dtype=np.float64)
    # Every compatible grid point is at most two integer grid indices from floor.
    base = np.floor((dxy+RADIUS)/STEP).astype(np.int64)
    for oy in range(-2,3):
        for ox in range(-2,3):
            ix,iy = base[:,0]+ox,base[:,1]+oy
            good = (ix>=0)&(ix<side)&(iy>=0)&(iy<side)
            if not good.any():
                continue
            gx,gy = ix[good],iy[good]
            sq = np.sum((dxy[good]-np.column_stack((gx*STEP-RADIUS,gy*STEP-RADIUS)))**2,axis=1)
            accepted = sq<=INLIER_RADIUS**2
            np.add.at(counts,(gy[accepted],gx[accepted]),1)
            np.add.at(residual,(gy[accepted],gx[accepted]),sq[accepted])
    best_count = int(counts.max())
    candidates = np.flatnonzero(counts.ravel()==best_count)
    best = int(candidates[np.argmin(residual.ravel()[candidates])])
    iy,ix = np.unravel_index(best,counts.shape)
    valid = best_count>=MIN_INLIERS
    result = dict(valid=valid,status='ok' if valid else 'insufficient_consensus',
        author_matches=int(len(a)),support_matches=int(len(aa)),inlier_count=best_count,
        displacement_xy=[int(ix*STEP-RADIUS),int(iy*STEP-RADIUS)] if valid else None,
        inlier_sum_squared_residual=float(residual[iy,ix]) if valid else None)
    return result

class AuthorMatcher:
    def __init__(self, name):
        self.name = name
        torch.manual_seed(20261030)
        if name == 'xfeat_star':
            sys.path.insert(0,str(HOME/'official'/'xfeat'))
            from modules.xfeat import XFeat
            self.model = XFeat(top_k=4096).eval()
        elif name == 'minima_loftr':
            sys.path.insert(0,str(HOME/'official'/'minima'))
            from third_party.LoFTR_minima.src.loftr import LoFTR, default_cfg
            from copy import deepcopy
            cfg = deepcopy(default_cfg)
            cfg['coarse']['temp_bug_fix'] = True
            cfg['match_coarse']['thr'] = 0.2
            self.model = LoFTR(config=cfg).eval()
            state = torch.load(str(HOME/'weights'/'minima_loftr.ckpt'),map_location='cpu',weights_only=False)
            self.model.load_state_dict(state['state_dict'],strict=True)
            del state
        else:
            raise ValueError(name)
    @torch.inference_mode()
    def match(self, a, b):
        ta = torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32))[None,None]
        tb = torch.from_numpy(np.ascontiguousarray(b,dtype=np.float32))[None,None]
        if self.name == 'xfeat_star':
            aa,bb = self.model.match_xfeat_star(ta,tb,top_k=4096)
            return np.asarray(aa),np.asarray(bb)
        batch = {'image0':ta,'image1':tb}
        self.model(batch)
        return batch['mkpts0_f'].cpu().numpy(),batch['mkpts1_f'].cpu().numpy()
