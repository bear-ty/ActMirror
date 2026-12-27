"""Composable rigid poses for procedural reconstruction. Units follow the caller.
Each transform maps local columns to its parent. Instances support leading batches.
No action vocabulary, detector or skeleton convention is required.
"""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.interpolate import PchipInterpolator

def compose(parent,local):
    A,p=parent
    B,q=local
    return np.asarray(A)@np.asarray(B),np.asarray(p)+(np.asarray(A)@np.asarray(q)[...,None])[...,0]

def relative(parent,world):
    A,p=parent
    B,q=world
    AT=np.asarray(A).swapaxes(-1,-2)
    return AT@np.asarray(B),(AT@(np.asarray(q)-np.asarray(p))[...,None])[...,0]

def travel(axis,angle=0.,distance=0.,origin=(0.,0.,0.)):
    """Independent continuous angle (radians, unwrapped) and axial displacement about a line.
    Also supports pure sliding or hinging. Compose with the mount transform in either frame.
    """
    axis=np.asarray(axis,float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1.e-10:raise ValueError('invalid axis')
    axis=axis/np.linalg.norm(axis)
    angle,distance=np.broadcast_arrays(angle,distance)
    R=Rotation.from_rotvec(angle.reshape(-1,1)*axis).as_matrix().reshape(angle.shape+(3,3))
    p=np.asarray(origin,float)
    return R,p-(R@p[...,None])[...,0]+distance[...,None]*axis

def blend(first,second,weight):
    """Shortest-arc blend of two pose proposals with a caller-supplied weight per time.
    Evaluate the poses for the same child first. Never blend across a whole unseen revolution.
    """
    A,p=first;B,q=second
    w=np.asarray(weight,float)
    if not np.isfinite(w).all() or np.any((w<0)|(w>1)):raise ValueError('expected blend factors in [0,1]')
    A,B=np.broadcast_arrays(A,B)
    delta=Rotation.from_matrix((A.swapaxes(-1,-2)@B).reshape(-1,3,3)).as_rotvec().reshape(A.shape[:-1])
    x=w[...,None]*delta
    r=Rotation.from_rotvec(x.reshape(-1,3)).as_matrix().reshape(x.shape[:-1]+(3,3))
    return A@r,(1-w[...,None])*np.asarray(p)+w[...,None]*np.asarray(q)

def bridge(start,stop,via,times):
    """A short free interval with exact endpoint poses and optional position waypoints.
    Times are increasing, endpoints included. 'via' is (time, xyz) pairs. Orientations
    follow eased SLERP. Callers can override translation or rotation independently.
    """
    t=np.array(times,float)
    if t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0):raise ValueError('ordered timestamps required')
    a,p=start;b,q=stop
    v=[(t[0],p),*via,(t[-1],q)]
    pos=PchipInterpolator([x for x,y in v],[y for x,y in v])(t)
    u=(t-t[0])/(t[-1]-t[0])
    return Slerp([0.,1.],Rotation.from_matrix([a,b]))(u*u*(3-2*u)).as_matrix(),pos
