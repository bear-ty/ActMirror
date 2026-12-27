"""Match two skin patches across a thin part with aligned, finite faces.
Optional differentiable objective for lip, flap, card or handle contacts. Coordinates
are in a chosen surface frame. The top plane is z=0, bottom z=-thickness.
"""
import torch

def pair(top,bottom,thickness,*,overrun,clearance,offset_weight=.28,edge_weight=2.,guide=None,guide_weight=.05):
    """Return per-example loss and indices into the opposing skin samples.
    overrun(xy) should give nonnegative distance outside the usable footprint.
    The footprint may be a strip, a convex patch or even a band around a hole.
    Supply skin samples on actual triangles, not a centre joint. Distances and
    thickness share caller units. Loss has squared distance units. Pair selection
    is discrete with gradients retained through the selected witnesses.
    This term does not cover collision or guarantee a supporting force.
    """
    if top.shape[:-2]!=bottom.shape[:-2] or top.shape[-1]!=3 or bottom.shape[-1]!=3 or min(top.shape[-2],bottom.shape[-2])<1:
        raise ValueError('expected compatible nonempty xyz point sets')
    def individual(x,z):
        xy=x[...,:2]
        score=(x[...,2]-z).square()+edge_weight*overrun(xy).square()
        if guide is not None:
            score=score+guide_weight*(xy-guide[...,None,:]).square().sum(-1)
        return score
    a=individual(top,clearance)
    b=individual(bottom,-thickness-clearance)
    delta=top[..., :,None,:2]-bottom[...,None,:,:2]
    energy=a[..., :,None]+b[...,None,:]+offset_weight*delta.square().sum(-1)
    val,k=energy.flatten(-2).min(-1)
    return val,k//bottom.shape[-2],k%bottom.shape[-2]
