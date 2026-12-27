"""WiLoR-mini observations, optionally using FAH's detector. Each hand gets a row.

Matches fah_video's frame_ptr, t, h, bbox, score, joints2d, joints3d, verts3d.
Multiple people and empty frames are preserved. Depth is a crop-camera estimate,
not metric registration, identity tracking or a replayable world pose.
"""
import argparse
import os
from pathlib import Path
import numpy as np


def decode(pred, h, center, size, K):
    """Undo the crop and left-hand reflection. The weak camera assumes square pixels."""
    from scipy.spatial.transform import Rotation
    v=pred["pred_vertices"].copy()
    j=pred["pred_keypoints_3d"].copy()
    axes=np.vstack([pred["global_orient"].reshape(-1,3),pred["hand_pose"].reshape(-1,3)])
    zoom,x,y=pred["pred_cam"].reshape(3)
    if h:
        x=-x
        v[:,0]*=-1
        j[:,0]*=-1
        axes[:,1:]*=-1
    scale=float(size*zoom)
    if scale<=0 or not np.isfinite(scale):
        raise ValueError("invalid weak camera")
    offset=np.r_[[x,y]+2*(center-K[:2,2])/scale,2*K[0,0]/scale]
    return dict(joints2d=(j[:,:2]+[x,y])*scale*.5+center,verts3d=v+offset,
                joints3d=j+offset,crop_offset=offset,rot=Rotation.from_rotvec(axes).as_matrix(),
                shape=pred["betas"].reshape(10))


def observe(frames, detector, infer, K, batch=10):
    """Frames are arbitrary-sized BGR arrays. infer accepts a batch of 256px crops."""
    import cv2
    if batch<1 or not np.isfinite(K).all() or K[0,0]<=0 or not np.isclose(K[0,0],K[1,1]):
        raise ValueError("positive batch size and square-pixel camera required")
    ptr=[0];buf=[];rows=[]
    def flush():
        pred=infer(np.stack([z[-1] for z in buf]))
        for r,(i,h,c,box,center,size,_) in enumerate(buf):
            state=decode({k:v[r] for k,v in pred.items()},h,center,size,K)
            rows.append(dict(t=i,h=h,score=c,bbox=box,**state))
        buf.clear()
    for i,im in enumerate(frames):
        boxes,conf,right=detector(im)
        if not len(boxes)==len(conf)==len(right):
            raise ValueError("inconsistent detector output")
        for b,c,r in zip(boxes,conf,right):
            b=np.asarray(b,float)
            center=(b[:2]+b[2:])*.5
            size=float(max(b[2:]-b[:2])*2.5)
            if size<=0 or not np.isfinite(b).all():
                raise ValueError("invalid crop")
            A=cv2.getRotationMatrix2D(tuple(center),0,256/size)
            A[:,2]+=128-center
            crop=cv2.warpAffine(im,A,(256,256))
            buf.append((i,int(not r),c,b,center,size,crop if r else crop[:,::-1].copy()))
            if len(buf)>=batch:flush()
        ptr.append(ptr[-1]+len(boxes))
    if buf:flush()
    if len(ptr)<2:raise ValueError("no decoded frames")
    shape=dict(t=(),h=(),score=(),bbox=(4,),joints2d=(21,2),joints3d=(21,3),
               verts3d=(778,3),crop_offset=(3,),rot=(16,3,3),shape=(10,))
    out=dict(frame_ptr=np.asarray(ptr,np.int64))
    for k,dims in shape.items():
        x=np.asarray([row[k] for row in rows],dtype={"t":np.int64,"h":np.uint8}.get(k,np.float32))
        if not np.isfinite(x).all():raise ValueError("nonfinite "+k)
        out[k]=x.reshape((len(rows),)+dims)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--mano",type=Path,default=os.getenv("EGO_MANO"))
    p.add_argument("--weights",type=Path,default=os.getenv("EGO_WILOR"))
    p.add_argument("--detector",type=Path)
    p.add_argument("--intrinsics",nargs=4,type=float,metavar=("FX","FY","CX","CY"))
    p.add_argument("--clock",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--batch",type=int,default=10)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if not a.detector and os.getenv("EGO_FAH"):
        a.detector=Path(os.environ["EGO_FAH"])/"shared/detector.pt"
    if not all([a.detector,a.weights,a.mano]):p.error("provide detector, weights and MANO paths")
    import cv2
    from fah.detector import WiLoRHandDetector
    from wilor_mini.models.wilor import WiLor
    import torch
    det=WiLoRHandDetector(str(a.detector),device=a.device,conf=.25,fast=True,half=a.device.startswith("cuda"))
    net=WiLor(mano_model_path=str(a.mano/"MANO_RIGHT.pkl"),mano_mean_path=str(a.mano/"mano_mean_params.npz"))
    state=torch.load(a.weights/"pretrained_models/wilor_final.ckpt",map_location="cpu",weights_only=True)
    rep=net.load_state_dict(state["state_dict"],strict=False)
    missing=set(rep.missing_keys) & set(dict(net.named_parameters()))
    if missing:raise ValueError(sorted(missing))
    del state
    net.to(a.device).float().eval()
    def predict(crops):
        with torch.inference_mode():
            z=net(torch.tensor(crops,device=a.device).float())
            return {k:v.cpu().numpy() for k,v in z.items()}
    cap=cv2.VideoCapture(str(a.source))
    if not cap.isOpened():raise OSError(a.source)
    w,h=[int(cap.get(i)) for i in (3,4)]
    fps=cap.get(5)
    fx,fy,cx,cy=a.intrinsics or [max(w,h)*.5]*2+[w/2,h/2]
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],np.float32)
    def frames():
        while True:
            ok,im=cap.read()
            if not ok:break
            if im.shape[:2]!=(h,w):raise ValueError("frame size changed")
            yield im
    try:
        out=observe(frames(),det,predict,K,a.batch)
        n=len(out["frame_ptr"])-1
        advertised=round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if advertised>0 and n!=advertised:
            print("check declared and decoded frame counts",advertised,n)
    finally:
        cap.release()
    if not a.clock and (fps<=0 or not np.isfinite(fps)):raise ValueError("supply timestamps")
    ts=np.load(a.clock,allow_pickle=False) if a.clock else np.rint(np.arange(n)*1e9/fps).astype("i8")
    if ts.shape!=(n,) or ts.dtype!=np.int64 or np.any(np.diff(ts)<=0):raise ValueError("clock")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("xb") as f:
        np.savez_compressed(f,**out,t_ns=ts,K=K,width=w,height=h,model="WiLoR-mini",
                            assumed_K=a.intrinsics is None,clock_source="input" if a.clock else "nominal_cfr")
    print(a.out,"frames",n,"hands",len(out["t"]),"empty",int(np.sum(np.diff(out["frame_ptr"])==0)))


if __name__=="__main__":
    main()
