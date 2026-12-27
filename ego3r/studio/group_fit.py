"""Optional rigid correction from 2-D evidence while preserving an assembled grasp.

The agent chooses the membership, time span, prior, observation model and any
new residuals. Group movement leaves internal geometry fixed at each instant.
Use a separate pose solve if the grasp itself is wrong.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def solve_delta(local, observed, *, pivot, camera, K, gain=1., pixel_scale=1.,
                protect=None, protect_scale=1., prior=None, extra=None, **options):
    """Fit one frame in world metres, OpenCV camera-to-world, pixel observations.

    local and protect are offsets from pivot in WORLD axes. At a candidate
    parameter vector x the corrected points are local @ A.T + p, where
    A = Exp(x[:3]) and p = pivot + x[3:] * .001. The translation parameters
    are millimetres for solver conditioning. Return scipy OptimizeResult,
    including x, cost, status and success. Match prior and bounds to these
    units. Caller decides whether to use this step and how to smooth it.

    gain per observed point multiplies the pixel residual. Zero skips missing
    evidence. protect anchors stay near their old image projections. Scales are
    positive per-point pixel tolerances. extra(A,p) can append residuals of
    fixed size, e.g. support, additional cameras or a stationary tool tip.
    """
    o=np.asarray(pivot,dtype=float).reshape(3)
    c=np.asarray(camera,dtype=float).reshape(4,4)
    k=np.asarray(K,dtype=float).reshape(3,3)
    xyz=np.asarray(local,dtype=float)
    uv=np.asarray(observed,dtype=float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or uv.shape!=(len(xyz),2):
        raise ValueError("expected N x 3 local points and N x 2 pixels")
    w=np.broadcast_to(np.asarray(gain,dtype=float),(len(xyz),))
    if np.any(w<0) or not np.isfinite(w).all():
        raise ValueError("invalid observation weights")
    mask=w>0
    if not mask.any():
        raise ValueError("no observed points with positive weight")
    def scale(v,count):
        s=np.broadcast_to(np.asarray(v,dtype=float),(count,))
        if not (np.isfinite(s) & (s>0)).all():
            raise ValueError("expected finite positive scales")
        return s
    err_scale=scale(pixel_scale,len(xyz))[mask,None]
    xyz,uv,w=xyz[mask],uv[mask],w[mask,None]
    if not all(np.isfinite(x).all() for x in [xyz,uv,c,k,o]):
        raise ValueError("invalid camera or active correspondences")
    def project(q):
        z=(q-c[:3,3])@c[:3,:3]@k.T
        if (z[:,2]<=0).any():
            raise ValueError("point behind camera, restrict the solve or revise initialization")
        return z[:,:2]/z[:,2:]
    if protect is not None:
        keep=np.asarray(protect,dtype=float).reshape(-1,3)
        uv0=project(keep+o)
        scale0=scale(protect_scale,len(keep))[:,None]
    if prior is not None:
        sigma=scale(prior,6)
    def residual(v):
        A=Rotation.from_rotvec(v[:3]).as_matrix()
        p=o+v[3:]*.001
        parts=[((project(xyz@A.T+p)-uv)*w/err_scale).ravel()]
        if protect is not None:
            parts.append(((project(keep@A.T+p)-uv0)/scale0).ravel())
        if prior is not None:
            parts.append(v/sigma)
        if extra is not None:
            parts.append(np.asarray(extra(A,p),dtype=float).ravel())
        return np.concatenate(parts)
    return least_squares(residual,np.zeros(6),**options)


def world_delta(pivots, corrections):
    """Map N pivot-relative solutions to move_group rotations and translations."""
    p=np.asarray(pivots,dtype=float)
    x=np.asarray(corrections,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or x.shape!=(len(p),6):
        raise ValueError("expected N x 3 pivots and N x 6 corrections")
    A=Rotation.from_rotvec(x[:,:3]).as_matrix()
    b=p+x[:,3:]*.001-(A@p[:,:,None])[...,0]
    return A,b
