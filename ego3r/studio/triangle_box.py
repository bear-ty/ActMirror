"""Signed separating-axis clearance for triangles and a finite rectangular solid.

Provide triangles in the local coordinate frame of an axis-aligned box centred at
zero. All coordinates and the three half extents use the same units. Negative
values mean overlap. A positive gap is a separating lower bound, not a point
distance. Intended for fitting, followed by an independent actual-mesh scan.
"""
import torch

def separation(triangles,half_extents,return_axis=False):
    """Tensors of shape (...,3,3) and (3,) or broadcastable (...,3).
    Witness directions are reselected at each evaluation and held fixed in the
    local gradient. Supports batches of moving boxes in their own frames.
    """
    if triangles.shape[-2:]!=(3,3) or not triangles.is_floating_point():
        raise ValueError('expected floating point triangles [..., 3, 3]')
    h=torch.as_tensor(half_extents,device=triangles.device,dtype=triangles.dtype)
    if h.shape[-1:]!=(3,):raise ValueError('expected three half extents')
    with torch.no_grad():
        tri=triangles.detach()
        edges=tri.roll(-1,dims=-2)-tri
        basis=torch.eye(3,device=tri.device,dtype=tri.dtype).expand_as(tri)
        normal=torch.cross(edges[...,:1,:],edges[...,1:2,:],dim=-1)
        cross=torch.cross(edges.unsqueeze(-2),basis.unsqueeze(-3),dim=-1).flatten(-3,-2)
        directions=torch.cat((basis,normal,cross),dim=-2)
        length=torch.linalg.vector_norm(directions,dim=-1,keepdim=True)
        directions=directions/length.clamp_min(torch.finfo(tri.dtype).tiny)
        radius=(directions.abs()*h.unsqueeze(-2)).sum(-1)
        # Explicit products avoid reduced-precision matmul on large offsets.
        projection=(directions.unsqueeze(-2)*tri.unsqueeze(-3)).sum(-1)
        positive=projection.amin(-1);negative=-projection.amax(-1)
        gap=torch.maximum(positive,negative)-radius
        gap=gap.masked_fill(length[...,0]==0,-torch.inf)
        best=gap.argmax(-1,keepdim=True)
        sign=torch.where(positive>=negative,1.,-1.).to(tri.dtype)
        axis=directions.gather(-2,best.unsqueeze(-1).expand(*best.shape,3)).squeeze(-2)
        axis=axis*sign.gather(-1,best)
    result=(triangles*axis.unsqueeze(-2)).sum(-1).amin(-1)-(axis.abs()*h).sum(-1)
    if return_axis:return result,axis
    return result
