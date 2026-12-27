"""Metric wrist trajectories for manipulation, independent of the hand rig.

T maps column points in wrist coordinates into the requested reference.
Default anatomical proxy: origin wrist, +Y towards middle MCP, +Z out of
the palmar surface, +X=Y cross Z. X points toward the index on R, pinky
on L. The frame follows skin landmarks, not the forearm or a robot TCP.
"""
import numpy as np


def _unit(v):
    norm=np.linalg.norm(v,axis=-1,keepdims=True)
    return v/np.where(norm>1e-7,norm,np.nan)


def from_landmarks(wrist,index,middle,pinky,side):
    """Construct palm axes from any four consistent metric landmarks."""
    if side not in ('R','L'):raise ValueError('side R or L')
    y=_unit(np.subtract(middle,wrist))
    z=_unit(np.cross(np.subtract(index,pinky)*(1 if side=='R' else -1),y))
    return np.stack((np.cross(y,z),y,z),axis=-1)


def frames(m,h,side,axes='palm'):
    """World wrist matrices, validity, derivation. No fallback to mano_transl."""
    mask=m['valid'] if 'valid' in m else m['mask']
    ok=mask[:,h].copy()
    T=np.full((len(ok),4,4),np.nan)
    T[:,3]=[0,0,0,1]
    J=m.get('J')
    standard=J is not None and J.shape==(len(T),2,21,3)
    if axes=='palm' and 'palm_world' in m:
        T[:]=m['palm_world'][:,h]
        if 'palm_valid' in m:ok &= m['palm_valid'][:,h]
        src='authored palm_world'
    elif axes=='palm' and standard:
        T[:,:3,3]=J[:,h,0]
        T[:,:3,:3]=from_landmarks(*(J[:,h,i] for i in (0,5,9,17)),side)
        src='wrist + MCP landmarks J[0,5,9,17]'
    elif axes=='mano' and standard and 'mano_rotmat' in m:
        T[:,:3,3]=J[:,h,0]
        T[:,:3,:3]=m['mano_rotmat'][:,h,0]
        src='MANO root at J[0]'
    elif axes not in ('mano','palm'):
        raise ValueError('axes must be palm or mano')
    else:
        src='unavailable'
    ok &= np.isfinite(T).all((1,2))
    T[~ok]=np.nan
    return T,ok,src


def track(ep,side,*,relative_to='world',axes='palm',part_to_object=None):
    """Use 'world', 'camera', or an object id. Optional rigid part offset(s).

    For an object actually named 'world' or 'camera', use ('object', id).
    All frames retained, NaN wherever either transform is unavailable.
    Availability, visibility, observation and inference are independent.
    """
    m=ep.motion
    h=ep.scene['human']['order'].index(side)
    T,ok,source=frames(m,h,side,axes)
    ref=None
    if relative_to=='camera':
        ref=m['C']
    elif relative_to not in (None,'world'):
        obj=relative_to[1] if isinstance(relative_to,tuple) and relative_to[0]=='object' else relative_to
        ref,usable=ep.track(obj)
        ok &= usable
    if part_to_object is not None:
        if ref is None or relative_to=='camera':raise ValueError('part needs an object frame')
        part=np.asarray(part_to_object,dtype=float)
        if part.shape not in ((4,4),T.shape):raise ValueError('part offset must be rigid 4x4 or N x 4 x 4')
        R=part[...,:3,:3]
        if not (np.allclose(part[...,3,:],[0,0,0,1]) and np.allclose(np.linalg.det(R),1,atol=1e-4)
                and np.allclose(R.swapaxes(-1,-2)@R,np.eye(3),atol=1e-4) and np.isfinite(part).all()):
            raise ValueError('invalid part frame')
        ref=ref@part
    if ref is not None:
        T[ok]=np.linalg.solve(ref[ok],T[ok])
        T[~ok]=np.nan
    out=dict(T=T,valid=ok,side=side,axes=axes,reference=relative_to or 'world',
             origin='wrist centre (m)',source=source,t_ns=m['t_ns'].copy(),frame=m['frame'].copy(),
             inference=m.get('hand_inference',np.full((ep.n,2),-1,dtype=np.int8))[:,h].copy(),
             observations={k[:-9]:v[:,h].copy() for k,v in m.items() if k.endswith('_observed') and v.shape==(ep.n,2)},
             scores={k[:-6]:v[:,h].copy() for k,v in m.items() if k.endswith('_score') and v.shape==(ep.n,2)})
    if part_to_object is not None:out['part_to_object']=part.copy()
    if 'shown' in m:out['shown']=m['shown'][:,h].copy()
    return out


def dynamics(T,valid,t_ns):
    """Timestamp-aware diagnostics, never differencing across absent poses.

    Angular change uses the geodesic; reversal compares consecutive angular
    velocity directions in the reference frame. Speed units m/s and deg/s.
    """
    n=len(valid)
    dt=np.diff(np.asarray(t_ns,dtype=np.int64))*1e-9
    if T.shape!=(n,4,4) or dt.shape!=(n-1,) or np.any(dt<=0):raise ValueError('unaligned wrist clock')
    pair=valid[1:] & valid[:-1]
    R=T[:,:3,:3]
    D=R[1:]@R[:-1].transpose(0,2,1)
    angle=np.arccos(np.clip((np.trace(D,axis1=1,axis2=2)-1)/2,-1,1))
    axis=_unit(np.stack([D[:,2,1]-D[:,1,2],D[:,0,2]-D[:,2,0],D[:,1,0]-D[:,0,1]],axis=-1))
    omega=np.where(pair,np.rad2deg(angle)/dt,np.nan)
    v=np.diff(T[:,:3,3],axis=0)/dt[:,None]
    v[~pair]=np.nan
    reversal=np.full(n,np.nan)
    if n>2:
        reversal[2:]=np.maximum(0,-(axis[1:]*axis[:-1]).sum(1))*np.minimum(omega[1:],omega[:-1])
    return dict(speed_m_s=np.r_[np.nan,np.linalg.norm(v,axis=1)],
                depth_m_s=np.r_[np.nan,v[:,2]],angular_deg_s=np.r_[np.nan,omega],
                reversal_deg_s=reversal)


def compare_motion(T,other,valid,t_ns,*,horizon_s=.2):
    """Relative rotation and depth change discrepancies over a short baseline.

    Aligned clocks, same reference. Use e.g. camera palms vs an independent
    image expert. A per-side constant wrist-axis offset cancels. These are
    disagreements, not ground-truth errors. Pairs never span missing poses.
    Values are indexed by interval end. start_index is zero based or -1.
    """
    t=np.asarray(t_ns,np.int64)
    n=len(t)
    if (T.shape!=(n,4,4) or other.shape!=T.shape or np.shape(valid)!=(n,)
        or np.any(np.diff(t)<=0) or not np.isfinite(horizon_s) or horizon_s<=0):
        raise ValueError('require synchronized wrist trajectories and a positive horizon')
    v=np.asarray(valid,bool)&np.isfinite(T).all((1,2))&np.isfinite(other).all((1,2))
    gap=np.cumsum(~v)
    b=np.arange(n)
    a=np.searchsorted(t,t-round(horizon_s*1e9),side='right')-1
    use=(a>=0)&(a<b)&v[a]&(gap[a]==gap)
    out=dict(start_index=np.where(use,a,-1),turn_delta_deg=np.full(n,np.nan),
             depth_change_delta_m=np.full(n,np.nan))
    a,b=a[use],b[use]
    def delta(U):
        return U[b,:3,:3]@U[a,:3,:3].transpose(0,2,1)
    cos=((delta(T)*delta(other)).sum((1,2))-1)/2
    out['turn_delta_deg'][use]=np.rad2deg(np.arccos(np.clip(cos,-1,1)))
    out['depth_change_delta_m'][use]=(T[b,2,3]-T[a,2,3])-(other[b,2,3]-other[a,2,3])
    return out
