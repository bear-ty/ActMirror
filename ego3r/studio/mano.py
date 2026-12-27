"""Optional, differentiable MANO skinning and independent parameter replay.

Only use trusted, licensed weights. World metres. Articulation rotations are
full local matrices, not PCA or residuals. Global rotation is at the wrist.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np

from .delivery import load, require, sha


class HandModel:
    """Reusable inside any Torch solve. No sequence-specific initialization."""
    def __init__(self, folder, side, *, device="cpu", flip_left_x=True):
        import smplx
        import torch
        require(side in ("R","L"),"side")
        path=Path(folder)/("MANO_RIGHT.pkl" if side=="R" else "MANO_LEFT.pkl")
        if not path.is_file():
            raise FileNotFoundError(path)
        self.side=side
        self.model=smplx.create(str(path),"mano",is_rhand=side=="R",use_pca=False,
                                flat_hand_mean=True).to(device)
        if side=="L" and flip_left_x:
            with torch.no_grad():
                self.model.shapedirs[:,0]*=-1
        self.model.requires_grad_(False)
        self.faces=np.array(self.model.faces,copy=True)
        self.weight_hash=sha(path)

    def __call__(self, betas, rotation, translation):
        """Tensor batches [B,10], [B,16,3,3], [B,3] -> vertices, ordered joints."""
        import torch
        from smplx.lbs import lbs
        m=self.model
        v,j=lbs(betas,rotation,m.v_template,m.shapedirs,m.posedirs,m.J_regressor,
                m.parents,m.lbs_weights,pose2rot=False)
        ids=[0]+sum(([k,k+1,k+2,16+i] for i,k in enumerate([13,1,4,10,7])),[])
        j=torch.cat([j[:,:16],v[:,[744,320,443,554,671]]],1)[:,ids]
        return v+translation[:,None],j+translation[:,None]


def reconstruct(m, folder, *, device="cpu", flip_left_x=True, batch=128):
    """Only parameters, validity and handedness are needed to build the skin."""
    import torch
    require(batch>0, "batch must be positive")
    n=len(m["valid"])
    V=np.full((n,2,778,3),np.nan,np.float32)
    J=np.full((n,2,21,3),np.nan,np.float32)
    faces=[]; weights={}
    with torch.no_grad():
        for h,side in enumerate(m["hands"].tolist()):
            model=HandModel(folder,side,device=device,flip_left_x=flip_left_x)
            weights[side]=model.weight_hash
            faces.append(model.faces)
            ids=np.flatnonzero(m["valid"][:,h])
            for start in range(0,len(ids),batch):
                k=ids[start:start+batch]
                v,j=model(*(torch.as_tensor(m[name][k,h],device=device,dtype=torch.float32)
                            for name in ("mano_betas","mano_rotmat","mano_transl")))
                V[k,h],J[k,h]=v.cpu().numpy(),j.cpu().numpy()
    return dict(V=V,J=J,faces=np.stack(faces)),weights


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="episode directory or standalone motion.npz")
    p.add_argument("--mano",type=Path,default=os.getenv("EGO_MANO"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--out",type=Path,help="write an independent reconstruction, never overwrite")
    p.add_argument("--no-left-flip",action="store_true",help="standalone NPZ with corrected model files")
    a=p.parse_args()
    if not a.mano:p.error("provide --mano or EGO_MANO")
    src=a.input
    if src.is_dir():
        e=load(src)
        require(e.scene["representation"]=="MANO", "choose the native motion reader")
        flip=e.scene["human"]["left_shapedirs_x_flip"]
        m=e.motion
        src=src/"motion.npz"
    else:
        flip=not a.no_left_flip
        with np.load(src,allow_pickle=False) as z:m=dict(z)
    # smplx emits shape diagnostics with print(). Preserve them on stderr
    # while reserving the CLI stdout stream for one JSON record.
    import contextlib, sys
    with contextlib.redirect_stdout(sys.stderr):
        built,weights=reconstruct(m,a.mano,device=a.device,flip_left_x=flip)
    res=dict(motion_sha256=sha(src),weights=weights,frames=len(m["valid"]),
             valid_samples=int(m["valid"].sum()),flip_left_x=flip)
    if "faces" in m:
        require(np.array_equal(built["faces"],m["faces"]),"MANO topology mismatch")
    for key in ("V","J"):
        if key in m:
            delta=built[key][m["valid"]]-m[key][m["valid"]]
            peak=float(np.linalg.norm(delta,axis=-1).max()*1000)
            res[key+"_max_mm"]=peak
            require(peak<.01, f"{key} mismatch {peak} mm")
    if a.out:
        with a.out.open("xb") as f:
            np.savez_compressed(f,**built,valid=m["valid"],hands=m["hands"],t_ns=m["t_ns"],
                                 motion_sha256=res["motion_sha256"])
    print(json.dumps(res))


if __name__=="__main__":
    main()
