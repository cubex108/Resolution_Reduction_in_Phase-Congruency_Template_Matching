"""Image transforms in explicit x/y pixel-centre coordinates; no target GT input."""
from __future__ import annotations
import math
import numpy as np
from scipy.ndimage import map_coordinates
WORK=512
CENTRE=np.array([256.,256.])

def affine_xy(angle_deg,scale):
    # Positive angle is visually counter-clockwise because image y points down.
    theta=math.radians(angle_deg)
    linear=scale*np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]],dtype=np.float64)
    offset=CENTRE-linear@CENTRE
    return linear,offset

def forward_xy(points,angle_deg,scale):
    linear,offset=affine_xy(angle_deg,scale)
    return np.asarray(points,dtype=np.float64)@linear.T+offset

def inverse_xy(points,angle_deg,scale):
    linear,offset=affine_xy(angle_deg,scale)
    return (np.asarray(points,dtype=np.float64)-offset)@np.linalg.inv(linear).T

def crop_origins(source_xy,nominal_target_xy):
    ao=np.floor(np.asarray(source_xy)+.5).astype(int)-256
    bo=np.floor(np.asarray(nominal_target_xy)+.5).astype(int)-266
    return tuple(ao[::-1].tolist()),tuple(bo[::-1].tolist())

def sampling_bounds(origin_yx,angle_deg,scale):
    corners=np.array([[0.,0.],[511.,0.],[0.,511.],[511.,511.]])
    samples=inverse_xy(corners,angle_deg,scale)+np.asarray(origin_yx[::-1])
    return samples.min(axis=0),samples.max(axis=0)

def make_work_images(source,target,source_xy,nominal_target_xy,angle_deg,scale):
    ao,bo=crop_origins(source_xy,nominal_target_xy)
    if min(ao)<0 or ao[0]+WORK>source.shape[0] or ao[1]+WORK>source.shape[1]:
        raise ValueError('source_work_outside_image')
    aw=source[ao[0]:ao[0]+WORK,ao[1]:ao[1]+WORK].copy()
    low,high=sampling_bounds(bo,angle_deg,scale)
    if np.any(low<0) or np.any(high>np.asarray(target.shape[::-1])-1):
        raise ValueError('target_sampling_outside_image')
    if angle_deg==0 and scale==1:
        bw=target[bo[0]:bo[0]+WORK,bo[1]:bo[1]+WORK].copy()
    else:
        yy,xx=np.mgrid[0:WORK,0:WORK]
        coords=inverse_xy(np.stack([xx,yy],axis=-1),angle_deg,scale)+np.asarray(bo[::-1])
        bw=map_coordinates(target,[coords[...,1],coords[...,0]],order=1,mode='constant',cval=np.nan,prefilter=False)
        bw=np.asarray(bw,dtype=np.float32)
    if not np.isfinite(aw).all() or not np.isfinite(bw).all():
        raise ValueError('nonfinite_work_image')
    return aw,bw,ao,bo
