"""Differentiable screening and fitting of multiple interacting rigid proxies.

Use small local sphere unions where defensible. These provide neither solid
containment nor certification on final meshes. Rigid parts, regressed skin
sites and sampled tools may be mixed. No mandatory units, device or solver.
"""
class SpherePairs:
    def __init__(self, owners, radii, *, pairs=None, device=None, dtype=None):
        """Integer owner per sphere. Optionally restrict to selected body pairs.
        gaps(world_centres) preserves arbitrary leading batch/time dimensions.
        Pair orientation follows sorted owner IDs. Witness sphere indices are
        in the original sphere list, not the per-owner list.
        """
        import torch
        import numpy as np
        ids = np.asarray(owners)
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("expected integer body IDs")
        r = torch.as_tensor(radii, device=device, dtype=dtype or torch.float32)
        if r.shape != ids.shape or not torch.isfinite(r).all() or not (r > 0).all():
            raise ValueError("positive, finite radius per sphere required")
        allowed = None if pairs is None else {tuple(sorted(p)) for p in pairs}
        links = {}
        for i, a in enumerate(ids.tolist()):
            for j, b in enumerate(ids.tolist()):
                if a < b and (allowed is None or (a,b) in allowed):
                    links.setdefault((a,b), []).append((i,j))
        if not links or (allowed is not None and set(links) != allowed):
            raise ValueError("missing or invalid body pair")
        self.pairs = tuple(sorted(links))
        self.radii = r
        left, right, group = zip(*((i,j,k) for k,p in enumerate(self.pairs) for i,j in links[p]))
        self.i, self.j, self.group = (torch.as_tensor(v, device=r.device) for v in (left,right,group))

    def gaps(self, centres):
        """Signed clearance for every cross-owner sphere pair, positive apart."""
        if centres.shape[-2:] != (len(self.radii),3):
            raise ValueError("expected (...,sphere count,3)")
        return ((centres.index_select(-2,self.i)-centres.index_select(-2,self.j)).norm(dim=-1)
                - (self.radii[self.i]+self.radii[self.j]))

    def closest(self, gaps, *, witnesses=False):
        """Reduce per-sphere gaps to closest per body pair. Optional (i,j) indices."""
        import torch
        if gaps.shape[-1] != len(self.i):
            raise ValueError("unexpected pair count")
        index = self.group.expand_as(gaps)
        d = gaps.new_full(gaps.shape[:-1]+(len(self.pairs),), float("inf"))
        d = d.scatter_reduce(-1,index,gaps,"amin",include_self=True)
        if not witnesses:
            return d
        with torch.no_grad():
            k = torch.arange(len(self.i),device=index.device)
            slots = index.new_full(d.shape,len(self.i))
            slots.scatter_reduce_(-1,index,torch.where(gaps==d.gather(-1,index),k,len(self.i)),"amin")
            if (slots == len(self.i)).any():
                raise ValueError("nonfinite or missing witnesses")
            return d, torch.stack((self.i[slots],self.j[slots]),-1)
