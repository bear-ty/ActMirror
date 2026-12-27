"""Find missed contacts and unintended persistence or re-contact.
These are runs of measured proximity under a specific Episode channel,
not assertions about grip, force, intent or absence of all skin contact.
"""
import numpy as np


def intervals(mask):
    """Consecutive true samples as one-based inclusive intervals."""
    x=np.asarray(mask,bool)
    if x.ndim!=1:raise ValueError("one dimensional mask required")
    edges=np.flatnonzero(np.diff(np.r_[False,x,False].astype(int)))
    return [[int(i+1),int(j)]for i,j in edges.reshape(-1,2)]


def inspect(ep,channel,hand,*,regions=None,parts=None,minimum=1,
            expect_near=(),expect_clear=()):
    """Inspect one fixed-target channel. Optional expectations are frame pairs.

    Returns the FULL duration including unexplained episodes. A region or part
    filter tests only the recorded closest witness. Hidden or invalid samples
    are reported separately. A valid inferred hand still has measured geometry.
    """
    m=ep.motion
    ch,=[c for c in ep.scene["contacts"] if c["prefix"]==channel]
    if "object_id" not in ch:raise ValueError("requires a fixed target channel")
    h=ep.scene["human"]["order"].index(hand)
    if ch.get("hand",hand)!=hand:raise ValueError("channel for another hand")
    names=list(ch["regions"])
    sel=names if regions is None else list(regions)
    if len(set(sel))!=len(sel) or not 1<=minimum<=len(sel):
        raise ValueError("check the region list and minimum")
    j=[names.index(name) for name in sel]
    def values(key):
        x=m[key]
        return (x if "hand" in ch else x[:,h])[:,j]
    active=values(ch["active"]).copy()
    if parts is not None:
        labels=list(parts)
        if not labels:raise ValueError("empty parts filter")
        active&=np.isin(values(channel+"_part"),labels)
    key=ch["object_id"]
    _,ok=ep.track(key)
    ok&=m["valid"][:,h]
    if "shown" in m:ok&=m["shown"][:,h]
    if ep.objects[key].get("shown"):ok&=m[ep.objects[key]["shown"]]
    near=active.sum(1)>=minimum
    def mask(spans):
        out=np.zeros(ep.n,bool)
        for start,stop in spans:
            if start>stop:raise ValueError("reversed interval")
            out[ep.index(start):ep.index(stop)+1]=True
        return out
    want=mask(expect_near)
    free=mask(expect_clear)
    if (want&free).any():raise ValueError("conflicting expectations")
    return dict(channel=channel,target=key,hand=hand,regions=sel,minimum=minimum,
                parts=None if parts is None else labels,radius_mm=ch.get("radius_mm"),
                expected_near=intervals(want),expected_clear=intervals(free),
                near=intervals(ok&near),unknown=intervals(~ok),
                missed=intervals(ok&want&~near),unexpected=intervals(ok&free&near),
                unchecked=intervals(~ok&(want|free)))
