"""Triangle vs convex shell support witnesses for contact repair.
Each cutting plane is valid for the entire solid, even after changing
the skin. Recompute after moving the solid's local geometry. Coordinates
of the skin must be in the solid's local frame throughout.
"""
import numpy as np


def support(triangle,planes):
    """Maximize a lower bound on clearance over convex combinations of
    supporting halfspaces. Equivalently minimize the largest plane residual
    anywhere on the triangle. A nonpositive optimum indicates intersection
    (including containment or touching) up to numerical precision. The
    returned separating direction can be used as a local optimization hint.
    Deep symmetric intersections may not determine any escape direction.
    """
    from scipy.optimize import linprog
    tri=np.asarray(triangle,float)
    hp=np.asarray(planes,float)
    if tri.shape!=(3,3) or hp.ndim!=2 or hp.shape[1]!=4 or not len(hp):
        raise ValueError("expected one triangle and halfspace rows")
    if not np.allclose(np.linalg.norm(hp[:,:3],axis=1),1):
        raise ValueError("expected unit normals")
    cost=hp[:,:3]@tri.T+hp[:,3:]
    result=linprog([0,0,0,1],np.c_[cost,-np.ones(len(hp))],np.zeros(len(hp)),
                   [[1,1,1,0]],[1],bounds=[(0,None)]*3+[(None,None)],method="highs")
    if not result.success:raise ValueError(result.message)
    normal=(-result.ineqlin.marginals)@hp
    mag=np.linalg.norm(normal[:3])
    return float(result.fun),result.x[:3],normal/mag if mag>1e-8 else None
