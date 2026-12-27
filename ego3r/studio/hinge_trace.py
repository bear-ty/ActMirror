"""Optional 1-DOF RGB edge likelihood and trajectory fit for a known joint.
All coordinates are in the caller's world units. No object or phase lookup.
The caller supplies hypotheses, physical limits, visible strip and free evidence weights.
"""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from scipy.sparse import diags,eye,vstack
def strip_scores(gray, K, C, axis, origin, offsets, points, inward, distances):
    """Sample transverse contrast along an edge, explicitly discounting missing pixels.
    inward points *into* the bright part, points are relative to the joint origin.
    Angles are radians. Returns direct support and visibility, never fills occlusions.
    """
    d=np.asarray(distances)
    if not np.any(d>0) or not np.any(d<0):raise ValueError("offsets must straddle the edge")
    coords=np.asarray(points)[:,None]+d[None,:,None]*np.asarray(inward)
    r=Rotation.from_rotvec(np.asarray(offsets)[:,None]*(np.asarray(axis)/np.linalg.norm(axis))).as_matrix()
    p=coords.reshape(-1,3)@r.transpose(0,2,1)+np.asarray(origin)-C[:3,3]
    pix=(p@C[:3,:3])@K.T
    xy=(pix[:,:,:2]/pix[:,:,2:]).astype('float32')
    ok=((xy>1)&(xy<[gray.shape[1]-2,gray.shape[0]-2])).all(-1)&(pix[:,:,2]>0)
    v=cv2.remap(gray,xy,None,cv2.INTER_LINEAR).astype('float32').reshape(len(r),-1,len(d))
    good=ok.reshape(v.shape).all(-1)
    s=v[:,:,d>0].mean(2)-v[:,:,d<0].mean(2)
    return (np.tanh(s/60.)*good).mean(1),good.mean(1)
def align(seed,delta,scores,confidence,lower,upper,prior_sigma,acc_sigma):
    """Fit one bounded curve with a soft prior, time consistency and optional edge data.
    Inputs use one common angular unit, sampled candidate offsets relative to seed.
    """
    seed=np.asarray(seed,float);n=len(seed)
    interp=CubicSpline(delta,np.asarray(scores),axis=1)
    if n<3 or interp.c.shape[-1]!=n:raise ValueError('expected scores shaped (frames, offsets) over at least 3 frames')
    acc=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    def fun(x):
        z=np.clip(x-seed,delta[0],delta[-1])
        # Only score the specified time, even on multi-minute sequences.
        k=np.clip(np.searchsorted(interp.x,z)-1,0,len(interp.x)-2)
        u=z-interp.x[k];a,b,c,d=interp.c[:,k,np.arange(n)]
        evidence=((a*u+b)*u+c)*u+d
        return np.r_[(x-seed)/prior_sigma,np.diff(x,2)/acc_sigma,confidence*(1-evidence)]
    return least_squares(fun,seed,bounds=(np.maximum(lower,seed+delta[0]),np.minimum(upper,seed+delta[-1])),
        jac_sparsity=vstack([eye(n),acc,eye(n)]).tocsr(),max_nfev=32).x
