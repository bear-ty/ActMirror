"""Optional local correction after changing shape or rolling a grip."""
import numpy as np


def match_clearance(proposal, reference_gap, surface, *, influence=1., iterations=3):
    """Match reference signed gaps on a new surface by normal projection.

    proposal (...,3) is the moved skin, in a consistent coordinate frame.
    reference_gap is the desired signed distance per site in the same units.
    surface(points) returns signed gaps and outward normals. Choose the correct
    *part and side* yourself. Mask unrelated sites with influence in [0,1].
    Outside-in normals, unsmoothed edges, and competing surfaces can make the
    result unusable. This does not ensure triangle, anatomical, temporal or
    collision constraints. Recheck the actual mesh before adoption.
    """
    q = np.asarray(proposal,float)
    if not q.ndim or q.shape[-1]!=3 or type(iterations) is not int or iterations<1:
        raise ValueError("expected (...,3) points and positive iteration count")
    target = np.broadcast_to(np.asarray(reference_gap,float),q.shape[:-1])
    w = np.broadcast_to(np.asarray(influence,float),target.shape)
    if (not np.isfinite(q).all() or not np.isfinite(w).all()
            or (w<0).any() or (w>1).any()):
        raise ValueError("invalid sites or influence")
    active=w>0
    if not active.any():
        return q.copy()
    if not np.isfinite(target[active]).all():
        raise ValueError("missing active target")
    x=q.copy()
    for _ in range(iterations):
        gap,normal=map(lambda a:np.asarray(a,float),surface(x))
        if gap.shape!=target.shape or normal.shape!=q.shape:
            raise ValueError("surface output must match input sites")
        n=normal[active]
        length=np.linalg.norm(n,axis=-1)
        if not (np.isfinite(gap[active]).all() and np.isfinite(length).all() and (length>0).all()):
            raise ValueError("invalid surface at active site")
        x[active] += ((target[active]-gap[active])/length)[:,None]*n
    return q+(x-q)*w[...,None]
