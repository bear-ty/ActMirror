"""Optional verified MANO seeds from FAH video fits. No temporal filling or detector substitution."""
import numpy as np


def capture(net, hands):
    """Snapshot FAH's *current* warm-start fit before its CUDA buffers are reused.

    The public API exposes the final mesh, not the optimizer state. Only accept
    unambiguous, freshly fitted sides on known backends. Replay is mandatory.
    """
    impl = getattr(net, "method", None)
    if getattr(impl, "mesh_fit_every", None) != 1 or not getattr(impl, "mesh_fit_warm", 0):
        return
    sides = [bool(h["is_right"]) for h in hands]
    for h, side in zip(hands, sides):
        z = getattr(impl, "_fit_prev", {}).get(side)
        if z is None or sides.count(side) != 1 or not h.get("mesh_param"):
            continue
        r,p,b = [np.asarray(x).copy() for x in z]
        if (r.shape,p.shape,b.shape)==((3,3),(45,),(10,)):
            h["_fit"] = np.r_[r.ravel(),p,b]


def align(v, root, target):
    """Recover the post-fit rigid placement. Row points, column rotations."""
    x = v - v.mean(1,keepdims=True)
    y = target - target.mean(1,keepdims=True)
    u,_,vt = np.linalg.svd(x.swapaxes(1,2) @ y)
    u[:,:,-1] *= np.sign(np.linalg.det(u @ vt))[:,None]
    rot = (u @ vt).swapaxes(1,2)
    wrist = target.mean(1) - ((v.mean(1)-root)[:,None] @ rot.swapaxes(1,2))[:,0]
    return rot, wrist


def verify(d, mano_dir, device, tol_mm=0.2):
    """Convert FAH right-rig poses to Studio's two rigs. Validate final cameraspace skin."""
    import torch
    from scipy.spatial.transform import Rotation
    from .mano import HandModel
    raw=d.pop("_fit")
    n=len(raw)
    def blank(*shape):
        return np.full((n,*shape),np.nan,np.float32)
    r,b,t,w=blank(16,3,3),blank(10),blank(3),blank(3)
    rms,peak=blank(),blank()
    with torch.no_grad():
        for side in range(2):
            ix=np.flatnonzero((d['h']==side)&np.isfinite(raw).all(1))
            if not len(ix):continue
            model=HandModel(mano_dir,"RL"[side],device=device)
            tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
            for i in range(0,len(ix),96):
                k=ix[i:i+96]
                p=raw[k]
                rot=np.broadcast_to(np.eye(3),(len(k),16,3,3)).copy()
                rot[:,0]=p[:,:9].reshape(-1,3,3)
                rot[:,1:]=Rotation.from_rotvec(p[:,9:54].reshape(-1,3)).as_matrix().reshape(-1,15,3,3)
                if side:
                    mirror=np.diag([-1.,1.,1.])
                    rot=mirror@rot@mirror
                beta=p[:,54:]
                z=tensor(np.zeros((len(k),3)))
                v,j=model(tensor(beta),tensor(rot),z)
                target=d["verts3d"][k].astype(float)
                root=j[:,0].cpu().numpy()
                fix,wrist=align(v.cpu().numpy().astype(float),root,target)
                rot[:,0]=fix@rot[:,0]
                translation=wrist-root
                V,J=model(tensor(beta),tensor(rot),tensor(translation))
                err=np.linalg.norm(V.cpu().numpy()-target,axis=-1)*1000
                rms[k]=np.sqrt(np.mean(err**2,axis=1))
                peak[k]=err.max(1)
                keep=(peak[k]<=tol_mm)&np.isfinite(err).all(1)
                ids=k[keep]
                r[ids],t[ids],b[ids],w[ids]=rot[keep],translation[keep],beta[keep],J[:,0].cpu().numpy()[keep]
    ok=np.isfinite(r).all(axis=(1,2,3))
    d.update(fit_rotmat_cam=r,fit_betas=b,fit_transl_cam=t,fit_wrist_cam=w,
             fit_valid=ok,fit_rms_mm=rms,fit_peak_mm=peak,fit_tolerance_mm=tol_mm,
             fit_convention="Studio flat-hand L/R, left shapedirs corrected. Camera m. Root rotation then 15 local. Use fit_wrist_cam as origin.")
    return d


def world(d, C):
    """Place camera observations with FAH's official extrinsics path, in input order."""
    from fah.world import place
    C=np.asarray(C,dtype=float)
    n=len(d["frame_ptr"])-1
    if (C.shape!=(n,4,4) or not np.isfinite(C).all() or
        not np.allclose(C[:,3],[0,0,0,1]) or not np.allclose(np.linalg.det(C[:,:3,:3]),1,atol=1e-4)
        or not np.allclose(C[:,:3,:3].swapaxes(1,2)@C[:,:3,:3],np.eye(3),atol=1e-4)):
        raise ValueError("requires aligned metric OpenCV camera-to-world poses")
    d['C']=C
    for key in ("joints3d","verts3d"):
        d[key+"_world"]=np.empty_like(d[key])
    for k,t in enumerate(d["t"]):
        placed=place([{key:d[key][k] for key in ("joints3d","verts3d")}],C[t])[0]
        for key in ("joints3d_world","verts3d_world"):
            d[key][k]=placed[key]
    if "fit_valid" in d:
        A=C[d['t']]
        d['fit_root_world']=A[:,:3,:3]@d['fit_rotmat_cam'][:,0]
        d['fit_wrist_world']=(A[:,:3,:3]@d['fit_wrist_cam'][...,None])[...,0]+A[:,:3,3]
    return d
