"""Torch penalties for an open cylindrical container in local coordinates.

The base is at z=0 and the mouth at z=height. Use after a radial broad phase.
Pass a nonnegative *distance* margin, in the same units as the mesh. The
returned values are signed constraint slack, NOT penetration depth. Keep
the hand inside a real cavity only when entry is plausible. Test the
assembled geometry separately, including the underside and any contents.
"""
import torch

def inner_slack(triangles,inner_radius,height,floor,margin=0.):
    """Clip triangles at the safety plane above the lip, test the inner wall.

    Each point of the clipped polygon is a convex combination of the surviving
    vertices and the edge-plane crossings. A vertex above the lip and far from
    the axis therefore need not fit through the hole. Smooth within each active
    set. At a coincident plane the closed lower half-space is tested.
    """
    if triangles.shape[-2:] != (3,3) or not triangles.is_floating_point():
        raise ValueError('Expected floating triangles [...,3,3]')
    if height<=floor or inner_radius<=0 or margin<0:
        raise ValueError('Invalid aperture')
    z=triangles[...,2]
    inside=z<=height+margin
    dz=z.roll(-1,-1)-z
    crossing=inside ^ inside.roll(-1,-1)
    u=(height+margin-z)/torch.where(crossing,dz,torch.ones_like(dz))
    xy=triangles[...,:2]
    new=xy+torch.where(crossing,u,torch.zeros_like(u))[...,None]*(xy.roll(-1,-2)-xy)
    radial=torch.linalg.vector_norm(torch.cat((xy,new),-2),dim=-1)
    valid=torch.cat([inside,crossing],-1)
    maximum=radial.masked_fill(~valid,0.).amax(-1)
    return torch.minimum(inner_radius-maximum,z.amin(-1)-floor)-margin

def shell_slack(triangles,outer_radius,inner_radius,height,floor,margin=0.):
    """A conservative choice between clearing the outside and fitting inside."""
    if inner_radius>=outer_radius:raise ValueError('Expected a positive wall thickness')
    if __package__:
        from .triangle_cylinder import separation
    else:
        from triangle_cylinder import separation
    g=separation(triangles-triangles.new_tensor((0.,0.,height*.5)),outer_radius,height*.5)
    return torch.maximum(g-margin,inner_slack(triangles,inner_radius,height,floor,margin))

def band_cost(pads,radius,height,radial,*,angle_scale,axial_weight=1.):
    """Per-pad squared distance to a lateral grasp band on a round part.

    pads (...,V,3) in part coordinates, radial (...,2) unit direction of
    the intended sector. radius includes the desired separation. height
    is the target z on the rim. angle_scale is a length, not degrees.
    Use a spatial contact witness and a separate non-intersection term.
    A joint position or a point on the top face is not a side grasp.
    """
    if pads.ndim<2 or pads.shape[-1]!=3 or pads.shape[-2]==0:
        raise ValueError('Need at least one point per pad')
    if radial.shape[-1]!=2 or radius<=0 or angle_scale<0 or axial_weight<=0:
        raise ValueError('Invalid band parameters')
    xy=pads[...,:2]
    r=torch.linalg.vector_norm(xy,dim=-1)
    direction=xy/r[...,None].clamp_min(1.e-7)
    lateral=(direction-radial[...,None,:]).square().sum(-1)
    cost=(r-radius).square()+axial_weight*(pads[...,2]-height).square()+angle_scale**2*lateral
    return cost.min(-1)
