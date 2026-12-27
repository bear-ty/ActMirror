"""Differentiable skin fold and edge stretch penalties for articulated surface fitting."""
import torch


class SkinStrain:
    """Carry template normals with the skeleton. Works on arbitrary triangulated LBS skin.

    Use rest_vertices [V,3] in the same units as the current skin. Weights [V,B]
    refer to a parent-first tree, with a single root. The rest pose has identity
    local rotations. The oriented area ratio is a soft proxy for folding, not
    a substitute for nonadjacent triangle collision tests.
    """
    def __init__(self, rest_vertices, faces, weights, parents):
        x = rest_vertices.detach()
        f = torch.as_tensor(faces,device=x.device,dtype=torch.long)
        w = torch.as_tensor(weights,device=x.device,dtype=x.dtype).detach()
        self.parents = tuple(map(int,parents))
        if (x.ndim!=2 or x.shape[1]!=3 or not torch.is_floating_point(x)
                or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(x)
                or not self.parents or w.shape!=(len(x),len(self.parents))
                or not bool(torch.isfinite(x).all())
                or not torch.allclose(w.sum(-1),torch.ones_like(w[:,0]),atol=1e-4)
                or bool((w<0).any())):
            raise ValueError("invalid reference mesh or LBS weights")
        if self.parents[0] not in (-1,0) or any(not 0<=p<k for k,p in enumerate(self.parents[1:],1)):
            raise ValueError("expected parent-first rotations")
        self.faces = f
        self.count = len(x)
        self.bones = w[f].mean(1)
        self.edges = torch.cat([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]]).sort(1).values.unique(dim=0)
        self.length = torch.linalg.vector_norm(x[self.edges[:,0]]-x[self.edges[:,1]],dim=-1)
        normal = self._normals(x[f])
        self.area = torch.linalg.vector_norm(normal,dim=-1)
        if (self.area<=0).any():
            raise ValueError("degenerate triangle in reference skin")
        self.normal = normal/self.area[:,None]

    @staticmethod
    def _normals(tri):
        return torch.cross(tri[...,1,:]-tri[...,0,:],tri[...,2,:]-tri[...,0,:],dim=-1)

    def ratios(self, skin, rotations):
        """Per-face oriented area and per-edge lengths, relative to the rest mesh."""
        n = len(skin)
        if skin.shape!=(n,self.count,3) or rotations.shape!=(n,len(self.parents),3,3):
            raise ValueError("expected [T,V,3] skin and [T,B,3,3] local rotations")
        bones = [rotations[:,0]]
        for k,p in enumerate(self.parents[1:],1):
            bones.append(bones[p] @ rotations[:,k])
        mix = (self.bones @ torch.stack(bones,dim=1).reshape(n,len(bones),9)).reshape(n,-1,3,3)
        expected = (mix @ self.normal[None,:,:,None]).squeeze(-1)
        ratio = (expected*self._normals(skin[:,self.faces])).sum(-1)/self.area
        e = self.edges
        length = torch.linalg.vector_norm(skin[:,e[:,0]]-skin[:,e[:,1]],dim=-1)/self.length
        return ratio,length

    def penalties(self, skin, rotations, *, min_area=.5, min_length=.75, max_length=1.35):
        """Unreduced costs so the caller may weight patches, phases and individual edges."""
        a, g = self.ratios(skin, rotations)
        return ((min_area-a).clamp_min(0).square(),(min_length-g).clamp_min(0).square(),
                (g-max_length).clamp_min(0).square())
