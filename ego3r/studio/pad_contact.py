"""Optional surface constraint for two disjoint contact patches, in caller units.
The patches may belong to different fingers on one hand. The separation
axis is inferred from their convex hulls or supplied explicitly. The solver
retains responsibility for triangle collisions elsewhere, including at transitions.
"""
import torch

def opposed(a,b,normal=None,steps=6):
    """Return a signed separating lower bound, a nearby pair and separating axis.
    Ascent on the dual of convex-hull distance, projected onto the unit sphere.
    A positive gap certifies disjoint patch interiors. Negative is inconclusive.
    Use loss on the returned live gap and witness; discrete choices are detached.
    """
    if a.shape[-1]!=3 or b.shape[-1]!=3 or min(a.shape[-2],b.shape[-2])<1:
        raise ValueError('expected nonempty xyz patches')
    def unit(x):return torch.nn.functional.normalize(x,dim=-1,eps=1e-8)
    shift=a[...,:1,:].detach()
    a=a-shift;b=b-shift
    with torch.no_grad():
        n=unit(a.mean(-2)-b.mean(-2) if normal is None else normal)
        scale=(a.std(-2,unbiased=False)+b.std(-2,unbiased=False)).norm(dim=-1,keepdim=True).clamp_min(1e-6)
        # Make the angular step small enough for widely separated patches.
        radius=torch.maximum(scale,(a.mean(-2)-b.mean(-2)).norm(dim=-1,keepdim=True))
        best=torch.full_like(n[...,:1],-torch.inf);axis=n
        for i in range(steps+1):
            u=(a*n.unsqueeze(-2)).sum(-1);v=(b*n.unsqueeze(-2)).sum(-1)
            score=u.amin(-1,keepdim=True)-v.amax(-1,keepdim=True)
            axis=torch.where(score>best,n,axis);best=torch.maximum(score,best)
            if i==steps:break
            k=(6+i*3)/scale
            g=(a*torch.softmax(-k*u,-1).unsqueeze(-1)).sum(-2)-(b*torch.softmax(k*v,-1).unsqueeze(-1)).sum(-2)
            n=unit(n+(.48/(1+i*.36))*(g-n*(g*n).sum(-1,keepdim=True))/radius)
    def take(v):
        return v.gather(-2,(v*axis.unsqueeze(-2)).sum(-1).argmin(-1)[...,None,None].expand(*axis.shape[:-1],1,3)).squeeze(-2)
    p=take(a);q=-take(-b)
    return ((p-q)*axis).sum(-1),p+shift.squeeze(-2),q+shift.squeeze(-2),axis
