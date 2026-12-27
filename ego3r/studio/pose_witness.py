"""Local triangle-separation proposals from user-selected deforming reference poses.

Accepts a sequence of skins in an arbitrary *common material frame*, such as
the wrist. The first skin should be the current result. Further skins can
come from interpolating toward a more open pose, neighbouring frames or any
other unoccluded reference chosen by the agent. These are witnesses, not
an anatomical prior. Reject invalid proposals; always rescan after edits.
"""
import numpy as np
from ego3r.studio.separation import triangle_axes


def from_examples(examples, faces, events, *, min_gap):
    """Return normals and source index for [sample, face_a, face_b] rows.

    Samples are fractional zero-based indices. Faces must be indexed using
    the actual mesh of this hand (mirroring can permute MANO face order).
    If no usable separation exists the source is -1 and normal zero.
    Iterates lazily to allow expensive example generators.
    """
    events=np.asarray(events,float)
    f=np.asarray(faces)
    if (events.ndim!=2 or events.shape[1]!=3 or not np.isfinite(events).all()
        or not np.isfinite(min_gap) or min_gap<=0 or f.ndim!=2 or f.shape[1]!=3):
        raise ValueError("expected Nx3 events, triangle faces, positive separation")
    t=events[:,0]
    ids=events[:,1:].astype(np.int64)
    if not np.array_equal(events[:,1:],ids) or (ids<0).any() or (ids>=len(f)).any():
        raise ValueError("invalid face index")
    i0=np.floor(t).astype(int)
    i1=np.ceil(t).astype(int)
    w=(t-i0)[:,None,None,None]
    mask=f[ids]
    source=np.full(len(t),-1,dtype=int)
    normals=np.zeros((len(t),3))
    for k,skin in enumerate(examples):
        x=np.asarray(skin)
        if (x.ndim!=3 or x.shape[2]!=3 or (i0<0).any() or (i1>=len(x)).any()
            or mask.min(initial=0)<0 or mask.max(initial=0)>=x.shape[1]):
            raise ValueError("check skin shape, sample and topology")
        left=np.flatnonzero(source<0)
        tri=mask[left]
        lo=x[i0[left,None,None],tri]
        hi=x[i1[left,None,None],tri]
        v=lo+(hi-lo)*w[left]
        n,g=triangle_axes(v[:,0],v[:,1])
        ok=(g>=min_gap)&np.isfinite(g)
        normals[left[ok]]=n[ok]
        source[left[ok]]=k
        if ok.all():break
    return normals,source


def torch_margin(first,second,axis):
    """Signed clearance of two xyz triangles along a selected unit axis.
    Inputs (...,3,3), (...,3,3), (...,3). Nonpositive is inconclusive on
    an arbitrary fixed axis. Never use a rejected reference for this loss.
    """
    n=axis[...,None,:]
    return (first*n).sum(-1).amin(-1)-(second*n).sum(-1).amax(-1)
