"""Optional optical constraints for an already projected deforming mesh.

The caller decides which points are visible (including any occluders) and how
much to trust them. The returned vectors refer to *point IDs*, not new absolute
poses. Trimmed evidence is not extrapolated through a missed interval.
"""
import numpy as np
from .planar import _flow

def patch_motion(gray0, gray1, xy0, xy1, *, visible=None, window=15, levels=2,
                 fb_px=1.2, max_error=22., max_correction=15.):
    """Return (observed displacement, accepted, round-trip error) in pixels.

    The projection into the next image seeds, but does not prescribe, flow.
    Each input is a 2D uint8 image or N x 2 coordinates in the same pixel
    convention. visible is a bool per point, e.g. visible at both endpoints.
    Rejected or unobservable vectors are NaN, never zero motion.
    """
    a,b=np.asarray(gray0),np.asarray(gray1)
    u,v=np.asarray(xy0,float),np.asarray(xy1,float)
    if a.ndim!=2 or a.shape!=b.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        raise ValueError("equal uint8 greyscale images expected")
    if u.ndim!=2 or u.shape[1]!=2 or u.shape!=v.shape:
        raise ValueError("aligned N x 2 sample positions expected")
    if window<3 or window%2!=1 or levels<0 or min(fb_px,max_error,max_correction)<=0:
        raise ValueError("invalid tracking configuration")
    mask=np.ones(len(u),bool) if visible is None else np.asarray(visible,bool).copy()
    if mask.shape!=(len(u),):raise ValueError("one visibility flag per sample")
    pad=window//2
    def inside(x):
        return ((x>=pad)&(x<np.array(a.shape[::-1])-pad)&np.isfinite(x)).all(1)
    mask&=inside(u)&inside(v)
    ids=np.flatnonzero(mask)
    delta=np.full_like(u,np.nan)
    error=np.full(len(u),np.inf)
    if len(ids):
        found,ok,residual,fb=_flow(a,b,u[ids],v[ids],window,levels)
        keep=ok&inside(found)&(fb<=fb_px)&(residual<=max_error)
        keep&=np.linalg.norm(found-v[ids],axis=1)<=max_correction
        error[ids]=np.where(ok,fb,np.inf)
        mask[ids]=keep
        delta[mask]=found[keep]-u[mask]
    return delta,mask,error
