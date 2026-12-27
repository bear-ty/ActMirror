"""Optional diagnostic for a temporary departure from a static support.
Independent of hand visibility. A candidate lift can be intentional, so never snap blindly.
"""
from .review import runs
import numpy as np
def departures(m,contact):
    out=[]
    for j,key in enumerate(contact['roots'].tolist()):
        z=contact['minz'][:,j];show=m[key+'_show'];near=(z>=-1)&(z<=3)&show
        for a,b in runs((z>3)&show):
            if b-a>30 or z[a:b+1].max()<14:continue
            if near[max(0,a-8):a].sum()<3 or near[b+1:b+9].sum()<3:continue
            gap=contact['gap'][a:b+1,:,j];valid=gap.min(-1)>=0
            seen=bool(np.any(valid&(gap.min(-1)<9)))
            out.append(dict(target=key,kind='temporary_lift',start=a,end=b,peak_mm=round(float(z[a:b+1].max()),2),
                observed_hand_near=seen,unknown_hands=int((~valid).sum()),review='check alternative supports and hand visibility'))
    return out

def footprint_margin(sites, point, up=(0.,0.,1.)):
    """Signed planar margin of a point above a finite support patch.

    Use actual ray hits or contact points (N,3), not a tabletop bounding box.
    Positive = inside the projected convex hull. Length units match input.
    Returns None for a degenerate footprint. Only a geometric, quasi-static
    cue: no friction, dynamics, mass inference or reachability is assumed.
    """
    from scipy.spatial import ConvexHull, QhullError
    p=np.asarray(point,float)
    x=np.asarray(sites,float)
    n=np.asarray(up,float)
    if p.shape!=(3,) or n.shape!=(3,) or x.ndim!=2 or x.shape[1]!=3:
        raise ValueError("expected 3D point, up and support array")
    if not np.isfinite(x).all() or not np.isfinite([n,p]).all() or np.linalg.norm(n)==0:
        raise ValueError("invalid support inputs")
    if len(x)<3:return None
    n=n/np.linalg.norm(n)
    u=np.cross(n,np.eye(3)[np.argmin(abs(n))])
    u/=np.linalg.norm(u)
    xy=(x-p)@np.stack([u,np.cross(n,u)],axis=1)
    try:
        edges=ConvexHull(xy).equations
    except QhullError:
        return None
    return float(np.min(-edges[:,2]/np.linalg.norm(edges[:,:2],axis=1)))
