"""Subframe geometry for baked mesh keys against a rigid, quaternion-keyed object.

All positions have the same units. The rigid rotations are local-to-world. Use
only for linear vertex keys in world space and shortest-arc linear quaternion
curves (normalized at evaluation), independently keyframed translations. Does
not assume a collision shape, MANO, a time window, or a solver.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def samples(rotations, fractions, intervals=None):
    r = np.asarray(rotations, float)
    if r.ndim != 3 or r.shape[1:] != (3,3) or len(r)<2 or not np.isfinite(r).all():
        raise ValueError("expected at least two finite rotations")
    if not (np.allclose(r.transpose(0,2,1) @ r, np.eye(3), atol=1e-4)
            and np.allclose(np.linalg.det(r),1,atol=1e-4)):
        raise ValueError("invalid rotation")
    a = np.asarray(fractions, float)
    if a.ndim != 1 or not a.size or not np.all((a>=0) & (a<=1)):
        raise ValueError("supply fractions between zero and one")
    k = np.arange(len(r)-1) if intervals is None else np.asarray(intervals)
    if k.ndim != 1 or not k.size or k.dtype.kind not in 'iu' or k.min()<0 or k.max()>=len(r)-1:
        raise ValueError("invalid zero-based start keys")
    q = Rotation.from_matrix(r).as_quat()
    i = np.repeat(k, len(a)).astype(np.int64)
    u = np.tile(a, len(k))
    qa, qb = q[i], q[i+1]
    qb = np.where(np.sum(qa*qb,axis=1,keepdims=True)<0, -qb, qb)
    mid = Rotation.from_quat(qa + u[:,None]*(qb-qa)).as_matrix()
    return i, u, mid

def local_samples(points, translations, plan):
    """Return (samples, vertices, 3) in the interpolated rigid frame, NumPy or Torch.

    'plan' is samples(...). Convert its arrays to tensors once for a Torch solve.
    Gradients can flow to both ends of a vertex or translation interval. If object
    rotations change, rebuild the plan or supply your differentiable rotations.
    """
    i, u, mid = plan
    if (points.ndim!=3 or points.shape[-1]!=3 or translations.shape!=(len(points),3)
        or i.ndim!=1 or u.shape!=i.shape or mid.shape!=(len(i),3,3)):
        raise ValueError("expected [T,V,3] vertices, [T,3] roots and a sampling plan")
    a = points[i] - translations[i,None,:]
    b = points[i+1] - translations[i+1,None,:]
    return (a + u[:,None,None]*(b-a)) @ mid

def keep_above(rotations, translations, corners, *, level=0., clearance=0., fractions=(.25,.5,.75)):
    """Raise required Z keys if a rigid support hull cuts a horizontal plane between keys.

    Includes exact keys. Returns nonnegative per-key offsets; share them with
    co-moving contact geometry if needed. This is a sampled test (no guarantee
    between samples). Restrict application to a valid support plane and window.
    """
    t = np.asarray(translations,float)
    xyz = np.asarray(corners,float)
    if (t.shape!=(len(rotations),3) or xyz.ndim!=2 or not len(xyz) or xyz.shape[1:]!=(3,)
        or not np.isfinite(t).all() or not np.isfinite(xyz).all()
        or not np.isfinite([level,clearance]).all() or clearance<0):
        raise ValueError("invalid translation, support or hull")
    i,u,mid = samples(rotations, fractions)
    bottom = (np.asarray(rotations)[:,2] @ xyz.T).min(1)+t[:,2]
    dz = np.maximum(0., level+clearance-bottom)
    low = (mid[:,2] @ xyz.T).min(1)+(1-u)*t[i,2]+u*t[i+1,2]
    needed = np.maximum(0.,level+clearance-low)
    np.maximum.at(dz,i,needed)
    np.maximum.at(dz,i+1,needed)
    return dz
