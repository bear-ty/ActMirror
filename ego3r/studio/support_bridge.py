"""Optional rigid-motion bridge across an unsupported interval.
Keep measured support segments exactly, including segments relative to a moving host.
The result is an initial trajectory. Check clearance and forces separately.
"""
import numpy as np
from scipy.spatial.transform import Rotation,RotationSpline
from scipy.interpolate import CubicSpline

def bridge(time,rot,xyz,leave,land,waypoints=()):
    """Interpolate inside (leave, land), bounded by observed support samples.
    time is strictly increasing, leave/land and waypoint indices are zero based.
    A waypoint is (index, rotation matrix, position) in the same world frame.
    Use neighbours on supported sides for velocity, avoid extrapolation at clip edges.
    Unobserved values strictly inside the gap can be NaN. No smoothing outside.
    """
    t=np.asarray(time,float)
    r=np.array(rot,float,copy=True)
    x=np.array(xyz,float,copy=True)
    n=len(t)
    if (t.shape!=(n,) or r.shape!=(n,3,3) or x.shape!=(n,3)
        or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not 0<=leave<land<n):
        raise ValueError('check clock, transforms and support indices')
    nodes=[leave]
    for i,a,p in waypoints:
        if not nodes[-1]<i<land:raise ValueError('provide ordered waypoints inside the gap')
        r[i]=a;x[i]=p;nodes.append(i)
    nodes.append(land)
    k=slice(leave+1,land)
    v0=(x[leave]-x[leave-1])/(t[leave]-t[leave-1]) if leave else np.zeros(3)
    v1=(x[land+1]-x[land])/(t[land+1]-t[land]) if land<n-1 else np.zeros(3)
    if land-leave>1:
        x[k]=CubicSpline(t[nodes],x[nodes],bc_type=((1,v0),(1,v1)))(t[k])
        ii=([leave-1] if leave else [])+nodes+([land+1] if land<n-1 else [])
        if np.any(np.abs(np.linalg.det(r[ii])-1)>1.e-4) or not np.isfinite(r[ii]).all() or not np.allclose(r[ii].transpose(0,2,1)@r[ii],np.eye(3),atol=1.e-4):
            raise ValueError('need finite proper rotations at knots')
        r[k]=RotationSpline(t[ii],Rotation.from_matrix(r[ii]))(t[k]).as_matrix()
    return r,x
