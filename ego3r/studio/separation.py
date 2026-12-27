"""Recover separating half-spaces for triangle pairs in a deforming mesh.

Use after a mesh scan to guide a local refit. Work in a frame carried by the
body part (e.g. wrist). A collision cannot define which side should move where.
Borrow directions from the closest clear pose within the same continuous take.
Distances and margin use the caller's units. This is a proposal, not a verifier.
"""
import numpy as np

def triangle_axes(a,b):
    """Unit vector pointing from triangle b to a, and signed projection gap.
    Shapes (...,3,3) for both ordered triangles. For separated triangles the
    gap is a lower bound on distance, not necessarily the shortest distance.
    """
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    if a.shape[-2:]!=(3,3):raise ValueError('expected xyz triangles')
    x,y=[np.roll(p,-1,axis=-2)-p for p in (a,b)]
    u,v=[np.cross(e[...,:1,:],e[...,1:2,:]) for e in (x,y)]
    cross=np.cross(x[..., :,None,:],y[...,None,:,:]).reshape(a.shape[:-2]+(9,3))
    directions=np.concatenate([u,v,cross,np.cross(u,x),np.cross(v,y),a-b],axis=-2)
    s=np.linalg.norm(directions,axis=-1,keepdims=True)
    keep=s[...,0]>1.e-15
    axes=directions/np.where(keep[...,None],s,1.)
    # Subtract the same origin to avoid precision loss far from the world origin.
    za=axes@(a-a[...,:1,:]).swapaxes(-1,-2)
    zb=axes@(b-a[...,:1,:]).swapaxes(-1,-2)
    ab=za.min(-1)-zb.max(-1)
    ba=zb.min(-1)-za.max(-1)
    score=np.where(keep,np.maximum(ab,ba),-np.inf)
    j=score.argmax(-1)[...,None]
    pick=np.take_along_axis(axes*np.where((ab>=ba)[...,None],1.,-1.),j[...,None],axis=-2)
    return pick[...,0,:],np.take_along_axis(score,j,axis=-1)[...,0]

def borrow_axes(vertices,faces,pairs,margin,*,max_frames=None):
    """One continuous take. Returns axes (T,P,3), raw gaps, and witness
    indices (T,P). Invalid entries have index -1 and zero axis. If no
    neighbour is usable the caller can supply a neutral pose or change the fit.
    Never use a zero direction as a valid separating constraint.
    """
    x=np.asarray(vertices);p=np.asarray(pairs,dtype=np.int64).reshape(-1,2)
    if margin<=0 or not np.isfinite(margin):raise ValueError('positive margin required')
    f=np.asarray(faces)[p]
    axes,gap=triangle_axes(x[:,f[:,0]],x[:,f[:,1]])
    t=np.arange(len(x))[:,None]
    ok=gap>=margin
    before=np.maximum.accumulate(np.where(ok,t,-len(x)),axis=0)
    after=np.minimum.accumulate(np.where(ok,t,2*len(x))[::-1],axis=0)[::-1]
    src=np.where(t-before<=after-t,before,after)
    good=(src>=0)&(src<len(x))
    if max_frames is not None:good&=np.abs(t-src)<=max_frames
    sel=axes[np.where(good,src,0),np.arange(len(p))]
    return np.where(good[...,None],sel,0.),gap,np.where(good,src,-1)

def boundary_plane(a,b,directions=None):
    """Return the strongest tested whole-mesh separating plane and signed gap.

    Positive or zero means no strict crossing along the reported unit normal.
    Negative is inconclusive for concave objects. No bounding-box overlap can
    prove penetration. Both point sets and axes must share a coordinate frame.
    """
    a,b=np.asarray(a,float),np.asarray(b,float)
    d=np.eye(3) if directions is None else np.asarray(directions,float)
    if any(x.ndim!=2 or x.shape[1]!=3 or not x.size or not np.isfinite(x).all() for x in (a,b,d)):
        raise ValueError("nonempty finite xyz arrays required")
    length=np.linalg.norm(d,axis=1)
    d=d[length>1e-12]/length[length>1e-12,None]
    if not len(d):raise ValueError("need nonzero direction")
    d=np.concatenate((d,-d))
    origin=b[0]
    lo=((a-origin)@d.T).min(0)
    hi=((b-origin)@d.T).max(0)
    i=int(np.argmax(lo-hi))
    return d[i],float(lo[i]-hi[i])
