"""Conservative differentiable clearance between triangles and a capped cylinder.

Use the cylinder's local frame (Z axis through the origin, centred on zero).
Take a small family of separating planes including oblique rim contacts. A
positive value certifies separation. A negative value can also mean an axis
is missing. Use independent triangle tests on the final asset.
"""
import torch
def separation(triangles,radius,half_height,return_axis=False):
    if triangles.shape[-2:]!=(3,3) or not triangles.is_floating_point():
        raise ValueError('Expected floating point triangles [...,3,3]')
    t=triangles
    def unit(v):return v/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1e-10)
    def support(n):
        return radius*torch.linalg.vector_norm(n[...,:2],dim=-1)+half_height*n[...,2].abs()
    with torch.no_grad():
        # Project to the transverse plane. Choose candidates from vertex
        # radii and closest points on projected edges.
        p=t[...,:2];edge=t.roll(-1,dims=-2)-t;e=edge[...,:2]
        u=(-(p*e).sum(-1,keepdim=True)/e.square().sum(-1,keepdim=True).clamp_min(1e-18)).clamp(0,1)
        rad=unit(torch.cat([p,p+u*e],dim=-2))
        horiz=torch.cat([rad,torch.zeros_like(rad[...,:1])],-1)
        n=torch.cross(edge[...,:1,:],edge[...,1:2,:],dim=-1)
        cap=torch.zeros_like(n);cap[...,2]=1.
        # In every meridian, test the normals to each projected triangle
        # edge. This catches a skin triangle straddling the lip with no
        # vertex strictly under the cap or strictly inside the radius.
        dx=(rad.unsqueeze(-2)*e.unsqueeze(-3)).sum(-1)
        dz=edge[...,None,:,2]
        side=torch.cat([rad.unsqueeze(-2)*dz.abs().unsqueeze(-1),(-dx*dz.sign()).unsqueeze(-1)],dim=-1)
        axes=unit(torch.cat([horiz,cap,-cap,n,-n,side.flatten(-3,-2)],dim=-2))
        val=(t.unsqueeze(-3)*axes.unsqueeze(-2)).sum(-1).amin(-1)-support(axes)
        val.masked_fill_(axes.square().sum(-1)<.99,-torch.inf)
        idx=val.argmax(-1,keepdim=True)
        chosen=axes.gather(-2,idx.unsqueeze(-1).expand(*idx.shape,3)).squeeze(-2)
    gap=(t*chosen.unsqueeze(-2)).sum(-1).amin(-1)-support(chosen)
    return (gap,chosen) if return_axis else gap

def candidates(triangles,radius,half_height,margin=0.):
    """Broad phase without a nearest-k cutoff. True means verify more precisely.

    Every point belongs to its triangle's axis-aligned bounds. The distance
    from these bounds to the axial interval and the radial disk therefore
    lower-bounds the triangle's distance to the solid. Coordinates must be
    in the same local frame as separation(). Re-evaluate when poses change.
    """
    if margin<0:raise ValueError('negative margin')
    if triangles.shape[-2:]!=(3,3):raise ValueError('expected triangles')
    with torch.no_grad():
        lo=triangles.amin(-2);hi=triangles.amax(-2)
        d=torch.maximum(lo,-hi).clamp_min(0)
        radial=(torch.linalg.vector_norm(d[...,:2],dim=-1)-radius).clamp_min(0)
        axial=(d[...,2]-half_height).clamp_min(0)
        return radial.square()+axial.square()<=margin*margin
