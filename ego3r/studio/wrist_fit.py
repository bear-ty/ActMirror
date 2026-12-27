"""Optional differentiable MANO fitting around measured wrist positions in millimetres.

A caller chooses the reference frame (camera, object or world), seed, time
windows and objective. No required observations or contact vocabulary.
"""
import torch
from smplx.lbs import batch_rodrigues
from ego3r.studio.skin_strain import SkinStrain


def rotation(q):
    return batch_rodrigues(q.reshape(-1,3)).reshape(*q.shape[:-1],3,3)


class WristFit:
    """Supply a HandModel, [T,10] betas, [T,16,3,3] seed and [T,3] wrist in mm."""
    def __init__(self, model, betas, seed, wrist):
        if seed.shape!=(len(wrist),16,3,3) or betas.shape!=(len(wrist),10) or wrist.shape!=(len(wrist),3):
            raise ValueError("incompatible trajectory dimensions")
        self.model=model
        self.betas=betas
        self.seed=seed
        self.wrist=wrist
        self.zero=torch.zeros_like(wrist)
        m=model.model
        self.faces=torch.as_tensor(model.faces,device=seed.device,dtype=torch.long)
        self.distal=[torch.where(m.lbs_weights[:,j]>.33)[0] for j in (15,3,6,12,9)]
        self.strain=SkinStrain(m.v_template*1000,model.faces,m.lbs_weights,m.parents.tolist())

    def __call__(self, q=None, shift=None):
        """q are left-multiplied local rotation vectors. shift moves the wrist in mm."""
        r=self.seed if q is None else rotation(q)@self.seed
        wrist=self.wrist if shift is None else self.wrist+shift
        v,j=self.model(self.betas,r,self.zero)
        translation=wrist-j[:,0]*1000
        return v*1000+translation[:,None],j*1000+translation[:,None],r,translation*.001

    def export(self,q=None,shift=None):
        """Standard motion fields for one hand in the chosen frame. Convert to world before saving."""
        v,j,r,t=self(q,shift)
        return dict(V=v*.001,J=j*.001,mano_rotmat=r,mano_transl=t,mano_betas=self.betas,faces=self.faces)

    def distal_points(self, v):
        return torch.stack([v[:,p].mean(1) for p in self.distal],1)


class SkinNeighbours:
    """Soft cost on nearby skin separated by long paths along the mesh.

    Nearest candidates are discrete and may be refreshed intermittently.
    Triangle folds and deep interpenetration still need independent handling.
    """
    def __init__(self, hand, exclude_mm=17., max_pairs=96):
        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path
        x=hand.model.model.v_template.detach().cpu().numpy()*1000
        e=hand.strain.edges.detach().cpu().numpy()
        graph=csr_matrix((np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1),e.T),shape=(len(x),len(x)))
        geod=shortest_path(graph,directed=False)
        self.skip=torch.as_tensor((geod<exclude_mm)|np.tril(np.ones_like(geod,dtype=bool)),device=hand.seed.device)
        if not isinstance(max_pairs,int) or max_pairs<1 or exclude_mm<0:
            raise ValueError("positive pair count and nonnegative exclusion radius required")
        self.count=min(max_pairs,len(x)**2)
        self.pairs=None

    def __call__(self,v,margin_mm=5.,refresh=True):
        if refresh or self.pairs is None:
            with torch.no_grad():
                ids=[]
                for batch in v.split(16):
                    d=torch.cdist(batch,batch).masked_fill_(self.skip,float('inf'))
                    ids.append(d.flatten(1).topk(self.count,largest=False).indices)
                self.pairs=torch.cat(ids)
        f=torch.arange(len(v),device=v.device)[:,None]
        a,b=self.pairs//v.shape[1],self.pairs%v.shape[1]
        d=torch.linalg.vector_norm(v[f,a]-v[f,b],dim=-1)
        return (margin_mm-d).clamp_min(0).square().masked_fill(self.skip[a,b],0)
