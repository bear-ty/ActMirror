"""Estimate the stroke needed under a moving skin sample on a finite control.

Caller provides the samples in a *rest* frame, +Z points out of the target.
Works in any consistent length unit. Does not infer actuation from proximity.
"""
import numpy as np

def clearance_stroke(points, size, travel, *, eligible=None, inset=0., clearance=0.):
    """Rectangular face centred at the origin. Positive travel moves along -Z.

    Returns arrays of length T. 'stroke' is the minimum motion needed to
    maintain the requested clearance for sampled points during eligible
    intervals, saturated at travel. 'residual' also measures unassigned or
    excessive intrusion. 'witness' indexes the input sample or -1. These
    are point constraints, not tests of edges, backfaces or neighbouring
    parts. Recheck swept meshes and timed release on actual geometry.
    """
    p=np.asarray(points,float)
    wh=np.asarray(size,float)
    if p.ndim!=3 or p.shape[2]!=3 or p.shape[1]==0:
        raise ValueError("expected T x P x 3 points")
    if wh.shape!=(2,) or not np.isfinite(wh).all() or np.any(wh<=2*inset):
        raise ValueError("finite positive face area after inset required")
    if not np.isfinite([travel,inset,clearance]).all() or min(travel,inset,clearance)<0:
        raise ValueError("invalid travel, inset or clearance")
    ok=np.ones(len(p),bool) if eligible is None else np.asarray(eligible)
    if ok.dtype!=np.bool_ or ok.shape!=(len(p),):
        raise ValueError("one boolean per time")
    inside=np.isfinite(p).all(2)&(np.abs(p[...,:2])<=wh*.5-inset).all(2)
    z=np.where(inside,p[...,2],np.inf)
    near=z.min(1)
    required=np.maximum(clearance-near,0.)
    step=np.where(ok,np.minimum(travel,required),0.)
    seen=np.isfinite(near)
    return dict(stroke=step,witness=np.where(seen,z.argmin(1),-1),
                gap=np.where(seen,near+step,np.nan),residual=required-step)

def axial_track(episode, object_id):
    """Read signed linear joint travel from an Episode, without duplicating tracks.

    Optional joint metadata on the child: type=prismatic, axis_parent and
    rest_parent_m. The latter is the position of the child's origin at zero
    travel. Distances outside the nominal range are not clamped. A nonzero
    transverse error calls for investigation. Rotation is returned separately.
    """
    o=episode.objects[object_id]
    j=o.get('joint') or {}
    if not o.get('parent') or j.get('type')!='prismatic':
        raise ValueError("expected a sliding part with a registered parent")
    axis=np.asarray(j.get('axis_parent'),float)
    rest=np.asarray(j.get('rest_parent_m'),float)
    if (axis.shape!=(3,) or rest.shape!=(3,) or not np.isfinite([axis,rest]).all()
            or np.linalg.norm(axis)<1.e-10):
        raise ValueError("expected finite axis and zero position in parent coordinates")
    axis=axis/np.linalg.norm(axis)
    track,ok=episode.track(object_id,relative_to=o['parent'])
    offset=track[:,:3,3]-rest
    dist=offset@axis
    return dict(valid=ok,travel_m=dist,
                transverse_m=np.linalg.norm(offset-dist[:,None]*axis,axis=-1),
                rotation=track[:,:3,:3])
